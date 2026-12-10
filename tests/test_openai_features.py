"""The OpenAI feature Functions, steps and reports, offline.

Each Function body runs against a stub client assigned to its ``_client``
(the CLIP batch-test pattern). The stubs return the SDK's real response types
and raise its real exception classes, so the error table in AUTHORING §3c is
checked against what openai 3.40 actually raises.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import time
from types import SimpleNamespace

import httpx2
import openai
import pyarrow as pa
import pytest
from openai.types import Decision, Moderation

from fe_examples.core.secrets import MissingSecretError
from fe_examples.core.types import decision_struct, output_fields
from fe_examples.examples.fineweb.embed import similarity_demo
from fe_examples.examples.openai_api import (
    common,
    decisions,
    embedding,
    moderation,
    reports,
)
from fe_examples.examples.openai_api import embed as embed_step
from tests._fakes import FakeConn, FakeTable, fake_config

URL = "https://api.openai.com/v1/x"
LEAKY = "Incorrect API key provided: sk-abc*****wxyz."


def _error(cls, status: int, code: str | None = None, param: str | None = None):
    request = httpx2.Request("POST", URL)
    response = httpx2.Response(status, request=request)
    body = {k: v for k, v in (("code", code), ("param", param)) if v} or None
    return cls(LEAKY, response=response, body=body)


def _usage() -> dict:
    return {
        "input_tokens": 10,
        "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 10,
    }


# --- decision_struct ------------------------------------------------------------


def test_decision_struct_maps_each_question_type_to_columns() -> None:
    schema = decision_struct(decisions.PRODUCT_QUESTIONS_JSON)
    assert [(f.name, str(f.type), f.nullable) for f in schema] == [
        ("predicted_category", "string", False),
        ("predicted_category_confidence", "double", False),
        ("price_tier", "double", False),
        ("price_tier_confidence", "double", False),
        ("p_outdoor", "double", False),
        ("status", "string", False),
    ]
    assert decision_struct(decisions.FINEWEB_QUESTIONS_JSON).names == [
        "edu_score",
        "edu_score_confidence",
        "p_code",
        "p_advert",
        "status",
    ]


@pytest.mark.parametrize(
    ("questions", "message"),
    [
        ([{"type": "predicate", "instructions": "x"}], "needs a name"),
        ([{"type": "ranking", "name": "a"}], "unknown question type"),
        (
            [{"type": "predicate", "name": "a"}, {"type": "predicate", "name": "a"}],
            "twice",
        ),
        ([{"type": "choice", "name": "status"}], "twice"),
        ([], "at least one"),
    ],
)
def test_decision_struct_refuses_a_bad_question_set(questions, message) -> None:
    with pytest.raises(ValueError, match=message):
        decision_struct(json.dumps(questions))


# --- packaging ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "questions"),
    [
        (decisions.build_product_signals_udf, decisions.PRODUCT_QUESTIONS_JSON),
        (decisions.build_fineweb_signals_udf, decisions.FINEWEB_QUESTIONS_JSON),
    ],
)
def test_decisions_packaging_inlines_its_question_set(cfg, build, questions) -> None:
    d = build(fake_config(gpu=True))  # a GPU config still gets a CPU Function
    rr = d.registration_request
    assert rr.runtime.gpu is None
    assert output_fields(d) == decision_struct(questions).names
    assert [f.name for f in rr.signature.initialization] == [
        "model",
        "max_concurrency",
        "max_retries",
    ]
    assert "OPENAI_API_KEY" not in rr.runtime.env
    src = base64.b64decode(rr.artifact.content.data).decode()
    ns: dict = {}
    exec(compile(src, "<udf>", "exec"), ns)
    shipped = ns["openai_decisions"]()
    assert shipped._questions == json.loads(questions)
    # The body builds the same Arrow type the client registered.
    assert shipped._type() == pa.struct(list(decision_struct(questions)))
    assert decisions.QUESTIONS_JSON == decisions.PRODUCT_QUESTIONS_JSON  # restored


def test_moderation_and_embedding_packaging(cfg) -> None:
    mod = moderation.build_moderation_udf(cfg)
    assert output_fields(mod) == list(moderation.MODERATION_FIELDS)
    assert len(moderation.MODERATION_FIELDS) == 3 + 13 + 1
    assert moderation.openai_moderation()._type() == pa.struct(
        list(moderation.moderation_schema())
    )
    small = embedding.build_openai_embedding_udf(cfg, dim=256)
    out = small.registration_request.signature.output
    assert out.arrow_type == "fixed_size_list<float32, 256>"
    src = base64.b64decode(small.registration_request.artifact.content.data).decode()
    assert "DIM = 256" in src
    assert embedding.DIM == 1536


def test_initialization_helpers_send_only_what_is_set() -> None:
    assert decisions.decisions_initialization() == {}
    assert decisions.decisions_initialization(model="m", max_concurrency=8) == {
        "model": "m",
        "max_concurrency": 8,
    }
    assert moderation.moderation_initialization(model="m") == {"model": "m"}
    assert embedding.embedding_initialization() == {}


# --- Decisions body -------------------------------------------------------------


def _decision(answers: list[dict]) -> Decision:
    return Decision.model_validate(
        {"answers": answers, "model": "gpt-6-luna", "usage": _usage()}
    )


PRODUCT_ANSWERS = [
    {
        "type": "choice",
        "name": "predicted_category",
        "choice": "apparel",
        "confidence": 0.9,
        "probabilities": [{"value": "apparel", "probability": 0.9}],
    },
    {
        "type": "score",
        "name": "price_tier",
        "score": 1.0,
        "confidence": 0.7,
        "probabilities": [{"label": "mid-range", "probability": 0.7, "value": 1}],
    },
    {"type": "predicate", "name": "outdoor", "probability": 0.8},
]


class _Decisions:
    """``client.decisions``: answers by input text, or raises what it is told to."""

    def __init__(self, by_text: dict):
        self.by_text = by_text
        self.calls: list[dict] = []
        self.decisions = self

    def create(self, *, model, input, questions):
        self.calls.append({"model": model, "input": input, "questions": questions})
        outcome = self.by_text[input]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _product_fn(by_text: dict):
    fn = decisions.openai_decisions(max_concurrency=2)
    fn._client = _Decisions(by_text)
    return fn


def _rows(result: pa.Array) -> list[dict]:
    return result.to_pylist()


def test_decisions_body_keeps_row_order_and_marks_empty_rows() -> None:
    fn = _product_fn({"a jacket": _decision(PRODUCT_ANSWERS)})
    out = fn(pa.array([None, "a jacket", "  "]))
    assert out.type == fn._type()
    empty, answered, blank = _rows(out)
    assert answered == {
        "predicted_category": "apparel",
        "predicted_category_confidence": 0.9,
        "price_tier": 1.0,
        "price_tier_confidence": 0.7,
        "p_outdoor": 0.8,
        "status": "ok",
    }
    for row in (empty, blank):
        assert row["status"] == "empty" and row["predicted_category"] == ""
        assert math.isnan(row["p_outdoor"])
    (call,) = fn._client.calls
    assert call["model"] == "gpt-6-luna" and len(call["questions"]) == 3


def test_a_refused_question_is_nan_and_named_while_the_rest_are_answered() -> None:
    answers = [*PRODUCT_ANSWERS[:2], {"type": "refusal", "name": "outdoor"}]
    (row,) = _rows(_product_fn({"x": _decision(answers)})(pa.array(["x"])))
    assert row["status"] == "refused:outdoor"
    assert math.isnan(row["p_outdoor"]) and row["predicted_category"] == "apparel"


def test_an_answer_of_the_wrong_type_or_a_missing_answer_counts_as_refused() -> None:
    wrong = [
        PRODUCT_ANSWERS[2],
        *PRODUCT_ANSWERS[1:2],
    ]  # predicate where a choice was asked
    (row,) = _rows(_product_fn({"x": _decision(wrong)})(pa.array(["x"])))
    assert row["status"] == "refused:predicted_category,outdoor"


def test_a_rejected_row_is_neutral_and_the_rest_of_the_batch_is_answered() -> None:
    fn = _product_fn(
        {
            "bad": _error(openai.BadRequestError, 400),
            "good": _decision(PRODUCT_ANSWERS),
        }
    )
    bad, good = _rows(fn(pa.array(["bad", "good"])))
    assert bad["status"] == "rejected" and math.isnan(bad["price_tier"])
    assert good["status"] == "ok"


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, None), (403, None), (404, "model_not_found"), (429, "insufficient_quota")],
)
def test_an_account_problem_fails_the_job_and_names_setup(status, code) -> None:
    cls = {
        401: openai.AuthenticationError,
        403: openai.PermissionDeniedError,
        404: openai.NotFoundError,
        429: openai.RateLimitError,
    }[status]
    fn = _product_fn({"x": _error(cls, status, code)})
    with pytest.raises(RuntimeError, match="openai-setup") as excinfo:
        fn(pa.array(["x"]))
    assert f"HTTP {status}" in str(excinfo.value)
    # OpenAI's own text never reaches the job failure: it echoes part of the key.
    assert "Incorrect" not in str(excinfo.value) and "wxyz" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__


def test_a_temporary_failure_raises_so_the_rows_stay_null() -> None:
    fn = _product_fn({"x": _error(openai.RateLimitError, 429, "rate_limit_exceeded")})
    with pytest.raises(openai.RateLimitError):
        fn(pa.array(["x"]))


def test_decisions_input_is_capped(monkeypatch) -> None:
    monkeypatch.setattr(decisions, "MAX_CHARS", 5)
    fn = _product_fn({"abcde": _decision(PRODUCT_ANSWERS)})
    fn(pa.array(["abcdefghij"]))
    assert fn._client.calls[0]["input"] == "abcde"


# --- Moderations body -----------------------------------------------------------


def _moderation(flagged: bool, top: str | None = None) -> Moderation:
    scores = dict.fromkeys(moderation.CATEGORIES, 0.01)
    if top:
        scores[top] = 0.95
    return Moderation.model_validate(
        {
            "flagged": flagged,
            "categories": {c: scores[c] > 0.5 for c in moderation.CATEGORIES},
            "category_scores": scores,
            "category_applied_input_types": {
                c: ["text"] for c in moderation.CATEGORIES
            },
        }
    )


class _Moderations:
    def __init__(self, reject: set[str] | None = None):
        self.reject = reject or set()
        self.calls: list[list[str]] = []
        self.moderations = self

    def create(self, *, model, input):
        self.calls.append(list(input))
        if self.reject & set(input):
            raise _error(openai.BadRequestError, 400)
        return SimpleNamespace(
            results=[
                _moderation("hate" in t, "hate" if "hate" in t else None) for t in input
            ]
        )


def test_moderation_body_scores_in_chunks_and_keeps_order(monkeypatch) -> None:
    monkeypatch.setattr(moderation, "BATCH_ROWS", 2)
    fn = moderation.openai_moderation()
    fn._client = _Moderations()
    rows = _rows(fn(pa.array(["calm", None, "hate speech", "fine"])))
    assert fn._client.calls == [["calm", "hate speech"], ["fine"]]
    calm, empty, hateful, _fine = rows
    assert calm["mod_status"] == "ok" and calm["mod_flagged"] is False
    assert hateful["mod_flagged"] is True and hateful["mod_top_category"] == "hate"
    assert hateful["mod_hate"] == pytest.approx(0.95)
    assert hateful["mod_self_harm_intent"] == pytest.approx(0.01)
    assert empty["mod_status"] == "empty" and math.isnan(empty["mod_top_score"])


def test_moderation_retries_a_rejected_chunk_singly() -> None:
    fn = moderation.openai_moderation()
    fn._client = _Moderations(reject={"bad"})
    good, bad = _rows(fn(pa.array(["good", "bad"])))
    assert fn._client.calls == [["good", "bad"], ["good"], ["bad"]]
    assert good["mod_status"] == "ok" and bad["mod_status"] == "rejected"


def test_moderation_account_problem_names_setup() -> None:
    fn = moderation.openai_moderation()
    fn._client = SimpleNamespace(
        moderations=SimpleNamespace(
            create=lambda **_: (_ for _ in ()).throw(
                _error(openai.AuthenticationError, 401)
            )
        )
    )
    with pytest.raises(RuntimeError, match="openai-setup"):
        fn(pa.array(["x"]))


# --- Embeddings body ------------------------------------------------------------


class _Embeddings:
    def __init__(self, reject: set[str] | None = None, error: Exception | None = None):
        self.reject = reject or set()
        self.error = error
        self.calls: list[dict] = []
        self.embeddings = self

    def create(self, *, model, input, dimensions):
        self.calls.append({"input": list(input), "dimensions": dimensions})
        if self.error is not None:
            raise self.error
        if self.reject & set(input):
            raise _error(openai.BadRequestError, 400)
        # Out of order on purpose: the body must place vectors by `index`.
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t))] * dimensions)
            for i, t in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)))


def test_embedding_body_places_vectors_by_index_and_zeroes_the_rest(
    monkeypatch,
) -> None:
    monkeypatch.setattr(embedding, "DIM", 3)
    fn = embedding.openai_embedding()
    fn._client = _Embeddings(reject={"bad"})
    out = fn(pa.array(["ab", None, "bad", "abcd"]))
    assert out.type == pa.list_(pa.field("item", pa.float32(), nullable=False), 3)
    assert out.to_pylist() == [[2.0] * 3, [0.0] * 3, [0.0] * 3, [4.0] * 3]
    assert fn._client.calls[0] == {"input": ["ab", "bad", "abcd"], "dimensions": 3}


def test_embedding_chunks_by_count_and_by_size(monkeypatch) -> None:
    monkeypatch.setattr(embedding, "BATCH_ROWS", 2)
    monkeypatch.setattr(embedding, "BATCH_CHARS", 5)
    todo = [(0, "aa"), (1, "bb"), (2, "cc"), (3, "dddddd"), (4, "e")]
    chunks = embedding.openai_embedding._chunks(todo)
    assert [[p for p, _ in c] for c in chunks] == [[0, 1], [2], [3], [4]]


def test_embedding_account_problem_names_setup(monkeypatch) -> None:
    monkeypatch.setattr(embedding, "DIM", 2)
    fn = embedding.openai_embedding()
    fn._client = _Embeddings(error=_error(openai.PermissionDeniedError, 403))
    with pytest.raises(RuntimeError, match="openai-setup"):
        fn(pa.array(["x"]))


def test_encode_query_uses_the_model_and_width(monkeypatch) -> None:
    client = _Embeddings()
    monkeypatch.setattr(openai, "OpenAI", lambda: client)
    assert embedding.encode_query("hi", dim=4) == [2.0] * 4
    assert client.calls == [{"input": ["hi"], "dimensions": 4}]


# --- client-side helpers --------------------------------------------------------


def _products(n: int = 5) -> FakeTable:
    return FakeTable(
        "fe_examples_products",
        [
            {
                "product_id": f"p{i}",
                "title": f"t{i}",
                "description": "x" * 40,
                "category": "garden",
                "word_count": 3,
            }
            for i in range(n)
        ],
    )


def test_ensure_snapshot_copies_once_caps_rows_and_resets(cfg, caplog) -> None:
    caplog.set_level(logging.INFO, logger="fe_examples")
    conn = FakeConn({"fe_examples_products": _products()})
    args = dict(
        source_table="products",
        table_name="openai_products",
        columns=common.PRODUCT_COLUMNS,
        input_column="description",
        rows=3,
    )
    target = common.ensure_snapshot(conn, cfg, reset=False, **args)
    copy = conn.tables[target]
    assert target == "fe_examples_openai_products" and len(copy.rows) == 3
    assert set(copy.rows[0]) == {"product_id", "title", "description", "category"}
    common.ensure_snapshot(conn, cfg, reset=False, **{**args, "rows": 5})
    assert len(conn.tables[target].rows) == 3  # left alone
    common.ensure_snapshot(conn, cfg, reset=True, **{**args, "rows": 5})
    assert len(conn.tables[target].rows) == 5
    assert "refreshing the rows still NULL" in caplog.text


def test_estimate_cost_counts_pending_rows_and_logs_that_rows_leave(caplog) -> None:
    caplog.set_level(logging.INFO, logger="fe_examples")
    table = _products(4)
    cost = common.estimate_cost(
        table,
        text_column="description",
        output_column="emb",
        model="gpt-6-luna",
        max_chars=20,
        tokens_per_row=95,
    )
    assert cost == pytest.approx(4 * (5 + 95) * 0.10 / 1_000_000)
    assert "The rows leave the cluster" in caplog.text
    table.rows[0]["emb"] = [1.0]
    for row in table.rows[1:]:
        row["emb"] = None
    later = common.estimate_cost(
        table,
        text_column="description",
        output_column="emb",
        model="gpt-6-luna",
        max_chars=20,
        tokens_per_row=95,
    )
    assert later == pytest.approx(cost * 3 / 4)
    assert (
        common.estimate_cost(
            table,
            text_column="description",
            output_column="emb",
            model="custom",
            max_chars=20,
        )
        == 0.0
    )
    assert "no price on file" in caplog.text


def test_openai_secrets_fail_before_registration(cfg) -> None:
    with pytest.raises(MissingSecretError, match="openai-setup"):
        common.openai_secrets(FakeConn(), cfg)
    conn = FakeConn()
    conn.secrets[(("fe_examples",), "openai_api_key")] = "sk-test"
    (binding,) = common.openai_secrets(conn, cfg)
    assert binding.env_variable == "OPENAI_API_KEY"


def test_similarity_demo_uses_the_given_encoder() -> None:
    table = FakeTable("t", [{"description": "a", "openai_embedding": [1.0, 0.0]}])
    seen: list[str] = []

    def encode(text: str) -> list[float]:
        seen.append(text)
        return [0.5, 0.5]

    query = table.search
    calls = []
    table.search = lambda q=None, **k: (calls.append(q), query(q, **k))[1]
    similarity_demo(
        table,
        vector_column="openai_embedding",
        text_column="description",
        query_text="warm",
        encode=encode,
    )
    assert seen == ["warm"] and calls == [[0.5, 0.5]]


def test_embed_step_falls_back_to_row_zero_when_the_query_cannot_be_embedded(
    monkeypatch, cfg, caplog
) -> None:
    caplog.set_level(logging.INFO, logger="fe_examples")
    conn = FakeConn({"fe_examples_products": _products(3)})
    conn.secrets[(("fe_examples",), "openai_api_key")] = "sk-test"
    monkeypatch.setattr(embed_step, "connect", lambda _cfg: conn)

    def no_key(*_a, **_k):
        raise openai.OpenAIError("The api_key client option must be set")

    monkeypatch.setattr(embed_step, "encode_query", no_key)
    embed_step.run(cfg, query_text="warm layer")
    assert "could not embed the query here" in caplog.text
    assert "openai_embedding" in conn.tables["fe_examples_openai_products"].schema.names


# --- reports --------------------------------------------------------------------


def test_as_float_skips_what_is_not_a_finite_number() -> None:
    assert reports.as_float("0.5") == 0.5
    assert [reports.as_float(v) for v in (None, "x", float("nan"), float("inf"))] == [
        None
    ] * 4


def test_accuracy_by_band() -> None:
    rows = [
        {
            "category": "a",
            "predicted_category": "a",
            "predicted_category_confidence": 0.95,
        },
        {
            "category": "a",
            "predicted_category": "b",
            "predicted_category_confidence": 0.92,
        },
        {
            "category": "b",
            "predicted_category": "b",
            "predicted_category_confidence": 0.6,
        },
        {
            "category": "b",
            "predicted_category": "",
            "predicted_category_confidence": 0.9,
        },
        {
            "category": "b",
            "predicted_category": "b",
            "predicted_category_confidence": float("nan"),
        },
    ]
    overall, bands = reports.accuracy_by_band(
        rows,
        truth="category",
        predicted="predicted_category",
        confidence="predicted_category_confidence",
    )
    assert overall == pytest.approx(2 / 3)
    assert bands == [
        ("0.0-0.5", 0, None),
        ("0.5-0.7", 1, 1.0),
        ("0.7-0.9", 0, None),
        ("0.9-1.0", 2, 0.5),
    ]
    assert (
        reports.accuracy_by_band([], truth="a", predicted="b", confidence="c")[0]
        is None
    )


def test_spearman() -> None:
    def rows(xs, ys):
        return [{"x": a, "y": b} for a, b in zip(xs, ys, strict=True)]

    assert reports.spearman(rows([1, 2, 3, 4], [10, 20, 30, 40]), "x", "y") == (1.0, 4)
    assert reports.spearman(rows([1, 2, 3, 4], [4, 3, 2, 1]), "x", "y")[
        0
    ] == pytest.approx(-1.0)
    # Ties share an average rank.
    rho, n = reports.spearman(rows([1, 1, 2, 3], [1, 2, 3, 4]), "x", "y")
    assert n == 4 and rho == pytest.approx(0.9486833)
    assert reports.spearman(rows([1, 2], [1, 2]), "x", "y") == (None, 2)
    assert reports.spearman(rows([1, 1, 1], [1, 2, 3]), "x", "y") == (None, 3)
    assert reports.spearman(rows([1, "x", 3, 4], [1, 2, None, 4]), "x", "y")[1] == 2


def test_flagged_by_category_status_counts_and_mean() -> None:
    rows = [
        {"mod_status": "ok", "mod_flagged": True, "mod_top_category": "hate"},
        {"mod_status": "ok", "mod_flagged": True, "mod_top_category": "hate"},
        {"mod_status": "ok", "mod_flagged": False, "mod_top_category": "violence"},
        {"mod_status": "empty", "mod_flagged": False, "mod_top_category": ""},
    ]
    assert reports.flagged_by_category(rows) == (3, 2, [("hate", 2)])
    assert reports.status_counts(rows, "mod_status") == {"ok": 3, "empty": 1}
    assert reports.mean([{"p": 0.2}, {"p": "x"}, {"p": 0.4}], "p") == pytest.approx(0.3)
    assert reports.mean([], "p") is None


# --- a 400 about the request, not the row ---------------------------------------
# A neutral value is never recomputed, so a 400 that every row would get (a bad
# model parameter, question set or width) must fail the job, not fill the table.


def _bad_param(param: str):
    return _error(openai.BadRequestError, 400, "invalid_value", param=param)


def test_decisions_request_parameter_error_fails_the_job() -> None:
    fn = _product_fn({"x": _bad_param("questions[1].levels")})
    with pytest.raises(RuntimeError, match=r"'questions\[1\]\.levels'") as excinfo:
        fn(pa.array(["x"]))
    assert "Incorrect" not in str(excinfo.value) and excinfo.value.__cause__ is None


def test_decisions_whole_batch_rejected_fails_the_job() -> None:
    bad = _error(openai.BadRequestError, 400, "invalid_value", param="input")
    fn = _product_fn({"a": bad, "b": bad})
    with pytest.raises(RuntimeError, match="rejected 2 rows in a row"):
        fn(pa.array(["a", "b", None]))  # the NULL row is not counted as sent


def test_a_single_rejected_row_is_still_neutral() -> None:
    fn = _product_fn({"a": _error(openai.BadRequestError, 400, param="input")})
    (row,) = _rows(fn(pa.array(["a"])))
    assert row["status"] == "rejected"


def test_embedding_request_parameter_error_fails_the_job(monkeypatch) -> None:
    monkeypatch.setattr(embedding, "DIM", 2)
    fn = embedding.openai_embedding()
    fn._client = _Embeddings(error=_bad_param("dimensions"))
    with pytest.raises(RuntimeError, match="'dimensions'"):
        fn(pa.array(["x", "y"]))


def test_embedding_whole_batch_rejected_fails_the_job(monkeypatch) -> None:
    monkeypatch.setattr(embedding, "DIM", 2)
    fn = embedding.openai_embedding()
    fn._client = _Embeddings(reject={"x", "y"})
    with pytest.raises(RuntimeError, match="rejected 2 rows in a row"):
        fn(pa.array(["x", "y"]))


def test_moderation_whole_batch_rejected_fails_the_job() -> None:
    fn = moderation.openai_moderation()
    fn._client = _Moderations(reject={"x", "y"})
    with pytest.raises(RuntimeError, match="rejected 2 rows in a row"):
        fn(pa.array(["x", "y"]))


def test_moderation_request_parameter_error_fails_the_job() -> None:
    fn = moderation.openai_moderation()
    fn._client = SimpleNamespace(
        moderations=SimpleNamespace(
            create=lambda **_: (_ for _ in ()).throw(_bad_param("model"))
        )
    )
    with pytest.raises(RuntimeError, match="'model'"):
        fn(pa.array(["x"]))


# --- fixes from the correctness pass ---------------------------------------------


def test_ensure_snapshot_copies_a_custom_input_column(cfg) -> None:
    conn = FakeConn({"fe_examples_products": _products()})
    args = dict(
        source_table="products",
        table_name="openai_products",
        columns=common.PRODUCT_COLUMNS,
        rows=3,
        reset=False,
    )
    target = common.ensure_snapshot(conn, cfg, input_column="word_count", **args)
    assert "word_count" in conn.tables[target].rows[0]
    with pytest.raises(ValueError, match="no column 'body' to send"):
        common.ensure_snapshot(
            conn, cfg, input_column="body", **{**args, "reset": True}
        )


def test_ensure_snapshot_refuses_an_old_copy_without_the_input_column(cfg) -> None:
    conn = FakeConn({"fe_examples_products": _products()})
    args = dict(
        source_table="products",
        table_name="openai_products",
        columns=common.PRODUCT_COLUMNS,
        rows=3,
    )
    common.ensure_snapshot(conn, cfg, input_column="description", reset=False, **args)
    with pytest.raises(ValueError, match="with --reset"):
        common.ensure_snapshot(
            conn, cfg, input_column="word_count", reset=False, **args
        )


def test_a_failed_decision_cancels_the_queued_requests() -> None:
    """One 401 fails the job; the rest of the batch must not be sent (and billed)."""
    texts = [f"row {i}" for i in range(10)]
    by_text = {t: _decision(PRODUCT_ANSWERS) for t in texts}
    by_text["row 0"] = _error(openai.AuthenticationError, 401)

    class Slow(_Decisions):
        def create(self, **kwargs):
            if kwargs["input"] != "row 0":
                time.sleep(0.2)  # still in flight when the cancel lands
            return super().create(**kwargs)

    fn = decisions.openai_decisions(max_concurrency=1)
    fn._client = Slow(by_text)
    with pytest.raises(RuntimeError, match="openai-setup"):
        fn(pa.array(texts))
    assert len(fn._client.calls) <= 2  # the failing call, and at most one in flight


def test_embedding_short_response_fails_instead_of_zeroing(monkeypatch) -> None:
    monkeypatch.setattr(embedding, "DIM", 2)

    class Short:
        def __init__(self):
            self.embeddings = self

        def create(self, *, model, input, dimensions):
            return SimpleNamespace(
                data=[SimpleNamespace(index=0, embedding=[1.0, 1.0])]
            )

    fn = embedding.openai_embedding()
    fn._client = Short()
    with pytest.raises(RuntimeError, match="returned 1 embeddings for 2 inputs"):
        fn(pa.array(["a", "b"]))


def test_query_vector_falls_back_only_for_openai_errors(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger="fe_examples")

    def refused(*_a, **_k):
        raise _error(openai.AuthenticationError, 401)

    monkeypatch.setattr(embed_step, "encode_query", refused)
    assert embed_step.query_vector("q", model="", dim=0) is None
    assert "AuthenticationError" in caplog.text and "wxyz" not in caplog.text

    def broken(*_a, **_k):
        raise KeyError("not an OpenAI error")

    monkeypatch.setattr(embed_step, "encode_query", broken)
    with pytest.raises(KeyError):
        embed_step.query_vector("q", model="", dim=0)


def test_embed_step_lets_a_failed_search_propagate(monkeypatch, cfg) -> None:
    conn = FakeConn({"fe_examples_products": _products(3)})
    conn.secrets[(("fe_examples",), "openai_api_key")] = "sk-test"
    monkeypatch.setattr(embed_step, "connect", lambda _cfg: conn)

    def failing_search(*_a, **_k):
        raise ValueError("query vector has 256 dims, column has 1536")

    monkeypatch.setattr(embed_step, "similarity_demo", failing_search)
    with pytest.raises(ValueError, match="256 dims"):
        embed_step.run(cfg)


# --- fixes from the second correctness pass ---------------------------------------


def test_embedding_account_problem_on_the_single_retry_hides_the_key(
    monkeypatch,
) -> None:
    """A 401 while retrying a refused chunk row by row still names setup, not the key."""
    monkeypatch.setattr(embedding, "DIM", 2)

    class _ThenUnauthorized(_Embeddings):
        def create(self, *, model, input, dimensions):
            if len(input) == 1:
                raise _error(openai.AuthenticationError, 401, "invalid_api_key")
            return super().create(model=model, input=input, dimensions=dimensions)

    fn = embedding.openai_embedding()
    fn._client = _ThenUnauthorized(reject={"bad"})
    with pytest.raises(RuntimeError, match="openai-setup") as excinfo:
        fn(pa.array(["ok", "bad"]))
    assert "sk-abc" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None


def test_stale_binding_names_reset_for_the_openai_steps(monkeypatch, cfg) -> None:
    from fe_examples.core.refresh import StaleFunctionBinding, _check_binding_is_current
    from fe_examples.examples.openai_api import moderate as moderate_step
    from tests.test_refresh import _Fn, _schema_with_binding, _Tbl

    table = _Tbl(_schema_with_binding("mod_flagged", "openai_moderation", "1"))
    with pytest.raises(StaleFunctionBinding, match="with --reset"):
        _check_binding_is_current(
            table,
            ["mod_flagged"],
            _Fn("openai_moderation", "2"),
            "t",
            common.STALE_REMEDY,
        )
    seen: dict = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop after the call")

    conn = FakeConn(
        {
            "fe_examples_fineweb_sample": FakeTable(
                "fe_examples_fineweb_sample", [{"id": "d0", "text": "x", "score": 3.0}]
            )
        }
    )
    conn.secrets[(("fe_examples",), "openai_api_key")] = "sk-test"
    monkeypatch.setattr(moderate_step, "connect", lambda _cfg: conn)
    monkeypatch.setattr(moderate_step, "add_function_column", capture)
    with pytest.raises(RuntimeError, match="stop after the call"):
        moderate_step.run(cfg)
    assert seen["stale_remedy"] == common.STALE_REMEDY


def test_rejections_are_counted_across_one_row_batches() -> None:
    bad = _error(openai.BadRequestError, 400, param="input")
    fn = _product_fn({"a": bad, "b": bad, "ok": _decision(PRODUCT_ANSWERS)})
    (first,) = _rows(fn(pa.array(["a"])))
    assert first["status"] == "rejected"
    fn(pa.array(["ok"]))  # a success resets the streak
    (again,) = _rows(fn(pa.array(["a"])))
    assert again["status"] == "rejected"
    with pytest.raises(RuntimeError, match="rejected 2 rows in a row"):
        fn(pa.array(["b"]))


def test_estimate_cost_sets_an_explicit_limit() -> None:
    table = _products(7)
    queries: list = []
    search = table.search
    table.search = lambda *a, **k: queries.append(search(*a, **k)) or queries[-1]
    common.estimate_cost(
        table,
        text_column="description",
        output_column="x",
        model="gpt-6-luna",
        max_chars=100,
    )
    assert queries[0]._limit == 7


def test_ensure_snapshot_warns_when_rows_differ_from_the_copy(cfg, caplog) -> None:
    caplog.set_level(logging.INFO, logger="fe_examples")
    conn = FakeConn({"fe_examples_products": _products()})
    args = dict(
        source_table="products",
        table_name="openai_products",
        columns=common.PRODUCT_COLUMNS,
        input_column="description",
        reset=False,
    )
    common.ensure_snapshot(conn, cfg, rows=3, **args)
    common.ensure_snapshot(conn, cfg, rows=3, **args)
    assert "applies only when the copy is made" not in caplog.text
    common.ensure_snapshot(conn, cfg, rows=5, **args)
    assert "holds 3 rows; --rows 5 applies only when the copy is made" in caplog.text


def test_rows_warning_allows_for_a_small_source(cfg, caplog) -> None:
    caplog.set_level(logging.INFO, logger="fe_examples")
    conn = FakeConn({"fe_examples_products": _products(5)})
    args = dict(
        source_table="products",
        table_name="openai_products",
        columns=common.PRODUCT_COLUMNS,
        input_column="description",
        reset=False,
    )
    common.ensure_snapshot(conn, cfg, rows=200, **args)  # the copy holds all 5
    common.ensure_snapshot(conn, cfg, rows=200, **args)
    assert "applies only when the copy is made" not in caplog.text
    common.ensure_snapshot(conn, cfg, rows=3, **args)
    assert "holds 5 rows; --rows 3 applies only when the copy is made" in caplog.text

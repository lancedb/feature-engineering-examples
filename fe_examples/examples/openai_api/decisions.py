"""Function: OpenAI Decisions, classification and scoring returned as probabilities.

``POST /v1/decisions`` answers up to 400 typed questions about one input in one
request, and bills input tokens only. Every question becomes columns (see
:func:`fe_examples.core.types.decision_struct`), so a threshold can be chosen
at query time (``WHERE p_outdoor > 0.8``) instead of being baked into a label.

The question set is the Function's output schema, so it is a module string
(``QUESTIONS_JSON``) inlined at packaging: :func:`build_product_signals_udf`
and :func:`build_fineweb_signals_udf` package the same class with different
question sets, as two Functions. The client builds the Arrow schema from the
same string.

One request per row; the rows of a batch run on ``max_concurrency`` threads.
Error handling follows AUTHORING §3c: a refused question is NaN (0.0 would
claim "certainly not") and named in ``status``.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import openai_pip
from fe_examples.core.types import decision_struct, input_schema, nullable_input

MODEL = "gpt-6-luna"
MAX_CHARS = 24_000
MAX_CONCURRENCY = 4
MAX_RETRIES = 5
TIMEOUT_S = 120.0

# The product catalog: category to check against `category`, an ordinal score,
# and a predicate. "other" is the fallback the Decisions guide recommends.
PRODUCT_QUESTIONS_JSON = """[
  {"type": "choice", "name": "predicted_category",
   "instructions": "Which store department sells this product?",
   "choices": [{"value": "apparel"}, {"value": "kitchen"}, {"value": "electronics"},
               {"value": "garden"}, {"value": "books"}, {"value": "other"}]},
  {"type": "score", "name": "price_tier",
   "instructions": "How expensive does this product sound?",
   "levels": [{"label": "budget"}, {"label": "mid-range"}, {"label": "premium"}]},
  {"type": "predicate", "name": "outdoor",
   "instructions": "The product is meant for outdoor use."}
]"""

# FineWeb pages: an educational-value score on FineWeb-Edu's own 0-5 scale, so
# it can be rank-correlated with the dataset's classifier `score`.
FINEWEB_QUESTIONS_JSON = """[
  {"type": "score", "name": "edu_score",
   "instructions": "How useful would this web page be for teaching, from primary school to grade school?",
   "levels": [
     {"label": "0", "description": "No educational value."},
     {"label": "1", "description": "A little information on an educational topic, mixed with ads or unrelated material."},
     {"label": "2", "description": "Touches on educational topics but is not organised for learning."},
     {"label": "3", "description": "Suitable for teaching; introduces concepts found in a school curriculum."},
     {"label": "4", "description": "Clearly instructional, like a textbook section or tutorial."},
     {"label": "5", "description": "Outstanding teaching material, ready to use in a lesson."}]},
  {"type": "predicate", "name": "code",
   "instructions": "The page contains source code."},
  {"type": "predicate", "name": "advert",
   "instructions": "The page is mainly advertising or promotion."}
]"""

QUESTIONS_JSON = PRODUCT_QUESTIONS_JSON  # rebound per Function by globals_override


class openai_decisions:
    """Answers ``QUESTIONS_JSON`` about each row, one Decisions request per row."""

    def __init__(self, model: str = "", max_concurrency: int = 0, max_retries: int = 0):
        import json

        self.model = model or MODEL
        self.max_concurrency = int(max_concurrency) or MAX_CONCURRENCY
        self.max_retries = int(max_retries) or MAX_RETRIES
        self._questions = json.loads(QUESTIONS_JSON)
        self._client = None
        self._rejected_streak = 0

    def _load(self):
        if self._client is None:
            import openai  # the key arrives as OPENAI_API_KEY through the Secret

            self._client = openai.OpenAI(
                max_retries=self.max_retries, timeout=TIMEOUT_S
            )
        return self._client

    def _columns(self) -> list:
        """``(column, is_text)`` in output order: the same rule as ``decision_struct``."""
        columns = []
        for question in self._questions:
            name, kind = question["name"], question["type"]
            if kind == "predicate":
                columns.append((f"p_{name}", False))
            else:
                columns.append((name, kind == "choice"))
                columns.append((f"{name}_confidence", False))
        return columns

    def _type(self) -> pa.DataType:
        fields = [
            pa.field(name, pa.string() if text else pa.float64(), nullable=False)
            for name, text in self._columns()
        ]
        fields.append(pa.field("status", pa.string(), nullable=False))
        return pa.struct(fields)

    def _blank(self, status: str) -> dict:
        row = {name: "" if text else float("nan") for name, text in self._columns()}
        row["status"] = status
        return row

    @staticmethod
    def _check_account(exc: Exception) -> None:
        """401, 403, an unknown model or no quota: no retry can help, and the fix is the key."""
        status = getattr(exc, "status_code", None)
        code = getattr(exc, "code", None)
        if status in (401, 403, 404) or code == "insufficient_quota":
            # Not chained: OpenAI's message can echo a masked fragment of the key.
            raise RuntimeError(
                f"OpenAI refused the request: HTTP {status} ({code or '-'}). Check the "
                "key and the model, then rotate the key with "
                "`OPENAI_API_KEY=sk-... uv run openai-setup`."
            ) from None

    @staticmethod
    def _check_request(exc: Exception) -> None:
        """A 400 naming a request parameter (model, dimensions, questions), not the row.

        Every row would be refused the same way, and a neutral value is never
        recomputed, so this fails the job and leaves the rows NULL.
        """
        param = str(getattr(exc, "param", None) or "")
        if param and not param.startswith("input"):
            status = getattr(exc, "status_code", None)
            code = getattr(exc, "code", None)
            raise RuntimeError(
                f"OpenAI refused the request's {param!r}: HTTP {status} "
                f"({code or '-'}). Every row would be refused the same way."
            ) from None

    def _check_batch(self, rejected: int, sent: int) -> None:
        """Rejections with no success in between point at the request, not the rows.

        Counted on the instance, across batches, so it still fires when the
        worker hands over one row at a time. Any batch with a success resets it.
        """
        if not sent:
            return
        if rejected < sent:
            self._rejected_streak = 0
            return
        self._rejected_streak += rejected
        if self._rejected_streak >= 2:
            raise RuntimeError(
                f"OpenAI rejected {self._rejected_streak} rows in a row with no "
                "success in between, which points at the request (model or "
                "parameters), not at the rows; they stay NULL."
            )

    def _answer(self, text: str) -> dict:
        import openai

        try:
            decision = self._load().decisions.create(
                model=self.model, input=text, questions=self._questions
            )
        except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
            self._check_request(exc)
            return self._blank("rejected")
        except openai.APIStatusError as exc:
            self._check_account(exc)
            raise
        row = self._blank("ok")
        refused = []
        answers = list(decision.answers)
        for index, question in enumerate(self._questions):
            name, kind = question["name"], question["type"]
            answer = answers[index] if index < len(answers) else None
            if answer is None or answer.type != kind:
                refused.append(name)  # a refusal, or an answer of another type
            elif kind == "predicate":
                row[f"p_{name}"] = float(answer.probability)
            elif kind == "choice":
                row[name] = str(answer.choice)
                row[f"{name}_confidence"] = float(answer.confidence)
            else:
                row[name] = float(answer.score)
                row[f"{name}_confidence"] = float(answer.confidence)
        if refused:
            row["status"] = "refused:" + ",".join(refused)
        return row

    def __call__(self, text: pa.Array) -> pa.Array:
        from concurrent.futures import ThreadPoolExecutor

        rows: list = [None] * len(text)
        todo = []
        for position, value in enumerate(text):
            raw = value.as_py()
            if raw is None or not str(raw).strip():
                rows[position] = self._blank("empty")
            else:
                todo.append((position, str(raw)[:MAX_CHARS]))
        if todo:
            with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
                futures = [pool.submit(self._answer, t) for _, t in todo]
                try:
                    for (position, _), future in zip(todo, futures, strict=True):
                        rows[position] = future.result()
                except BaseException:
                    # The first failure fails the job: those rows stay NULL and
                    # the next refresh asks again. Cancel what is still queued,
                    # or the pool sends (and bills) every remaining request first.
                    for future in futures:
                        future.cancel()
                    raise
            rejected = sum(rows[p]["status"] == "rejected" for p, _ in todo)
            self._check_batch(rejected, len(todo))
        return pa.array(rows, type=self._type())

    def close(self) -> None:
        self._client = None


def _build(cfg: Any, *, name: str, questions_json: str):
    return package_udf(
        openai_decisions,
        cfg=cfg,
        name=name,
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=decision_struct(questions_json),
        pip=openai_pip(),
        gpu=False,
        globals_override={"QUESTIONS_JSON": questions_json},
    )


def build_product_signals_udf(cfg: Any):
    """Category, price tier and an outdoor predicate for a product description."""
    return _build(
        cfg, name="openai_product_signals", questions_json=PRODUCT_QUESTIONS_JSON
    )


def build_fineweb_signals_udf(cfg: Any):
    """Educational value on FineWeb-Edu's scale, plus code and advertising predicates."""
    return _build(
        cfg, name="openai_fineweb_signals", questions_json=FINEWEB_QUESTIONS_JSON
    )


def decisions_initialization(
    *, model: str = "", max_concurrency: int = 0
) -> dict[str, Any]:
    """Initialization values for a binding; empty means the module defaults."""
    values: dict[str, Any] = {}
    if model:
        values["model"] = model
    if max_concurrency:
        values["max_concurrency"] = int(max_concurrency)
    return values

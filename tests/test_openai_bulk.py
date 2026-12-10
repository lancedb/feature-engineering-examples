"""The bulk embedding example offline: Function body, planning, diagnostics, steps, report.

The Function body runs against a stub client on ``_client`` (raising the SDK's
real exception classes) and a fake tokenizer on ``_enc`` that makes one token
per character, so no test needs tiktoken's download or an OpenAI key. A fake
clock stands in for ``time.monotonic``/``time.sleep`` wherever the limiter
waits.
"""

from __future__ import annotations

import base64
import json
import logging
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pyarrow as pa
import pytest
from pypdf import PdfReader

from fe_examples.core import jobs as jobs_mod
from fe_examples.core.refresh import add_function_column
from fe_examples.core.types import output_fields
from fe_examples.examples.openai_api import bulk, bulk_embedding, bulk_plan, bulk_report
from tests._fakes import FakeConn, FakeJob, FakeJobInfo, FakeTable, refresh_result

URL = "https://api.openai.com/v1/embeddings"
LEAKY = "Incorrect API key provided: sk-abc*****wxyz."
CREATION = 1_794_339_532_345

# A real function_refresh summary from the demos cluster (2026-11-10), trimmed.
SUMMARY = {
    "supervisor_started_at_millis": 1_794_339_535_464,
    "planned_at_millis": 1_794_339_536_019,
    "first_worker_launched_at_millis": 1_794_339_536_570,
    "first_worker_ready_at_millis": 1_794_339_537_821,
    "last_worker_ready_at_millis": 1_794_339_538_149,
    "first_split_started_at_millis": 1_794_339_538_577,
    "last_split_finished_at_millis": 1_794_339_544_929,
    "publications_done_at_millis": 1_794_339_548_630,
    "finished_at_millis": 1_794_339_550_068,
    "workers_launched": 5,
    "splits": 20,
    "batches": 40,
    "batch_latency_p50_millis": 1000,
    "batch_latency_p95_millis": 1688,
}


def _events() -> list[dict]:
    """The event shapes a refresh job records, one of each (payloads as JSON text)."""
    split = {
        "task_id": "split-1",
        "split_id": "0-30-40",
        "fragment_id": 0,
        "worker_id": "function-worker-a",
        "row_start": 30,
        "row_end": 40,
        "rows_assigned": 10,
        "batches": 2,
        "attempts": 1,
        "started_at_millis": CREATION + 6_244,
        "finished_at_millis": CREATION + 10_244,
        "execution_millis": 2151,
        "batch_latency": {"max_micros": 1_385_916},
        "slot_wait_millis": 1733,
        "upload_millis": 27,
        "finalize_millis": 50,
    }
    return [
        {"state": "created", "updated_at_millis": CREATION, "payload": "{}"},
        {"state": "queued", "updated_at_millis": CREATION + 942, "payload": "{}"},
        {
            "state": "in_progress",
            "updated_at_millis": CREATION + 1_281,
            "payload": json.dumps({"phase": "execution_started"}),
        },
        {
            "state": "claim",
            "updated_at_millis": CREATION + 5_930,
            "claim_entity": "execute/split-1",
            "payload": json.dumps({"retry_attempt": 0, "executor_processes": 1}),
        },
        {
            "state": "claim_complete",
            "updated_at_millis": CREATION + 10_475,
            "claim_entity": "execute/split-1",
            "rows_processed": 10,
            "payload": json.dumps(
                {
                    "outcome": "completed",
                    "function_worker_completion": {
                        "worker_id": "function-worker-a",
                        "resource_class": "shape-x",
                        "utilization": {
                            "cpu_utilization": 0.43,
                            "peak_memory_bytes": 371_937_280,
                            "memory_limit_bytes": 8_589_934_592,
                        },
                    },
                    "function_refresh_split_records": [split],
                }
            ),
        },
        {
            "state": "in_progress",
            "updated_at_millis": CREATION + 19_790,
            "payload": json.dumps(
                {
                    "function_refresh_resource_decision": {
                        "action": "reap_job",
                        "worker_count": 0,
                        "reason": "clean up",
                    }
                }
            ),
        },
        {"state": "claim_complete", "updated_at_millis": CREATION + 3, "payload": "x"},
    ]


# --- stubs ----------------------------------------------------------------------


class FakeEncoding:
    """One token per character; the ids are code points."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode_ordinary_batch(self, texts, num_threads=8):
        self.calls.append(list(texts))
        return [[ord(c) for c in t] for t in texts]


class _Raw:
    def __init__(self, data: list, headers: dict) -> None:
        self.headers = headers
        self._data = data

    def parse(self):
        return SimpleNamespace(data=self._data)


class _Embeddings:
    """``client.embeddings.with_raw_response.create``; an input starting with ``!`` is refused."""

    def __init__(self, errors=None, headers=None, short=False) -> None:
        self.embeddings = self
        self.with_raw_response = self
        self.errors = list(errors or [])
        self.headers = dict(headers or {})
        self.short = short
        self.calls: list[list[list[int]]] = []

    def create(self, *, model, input, dimensions):
        self.calls.append([list(i) for i in input])
        if self.errors:
            raise self.errors.pop(0)
        if any(ids and chr(ids[0]) == "!" for ids in input):
            raise _error(openai.BadRequestError, 400, param="input")
        data = [
            SimpleNamespace(index=i, embedding=[float(len(ids))] * dimensions)
            for i, ids in enumerate(input)
        ]
        if self.short:
            data = data[:-1]
        return _Raw(list(reversed(data)), self.headers)  # out of order on purpose


def _error(cls, status, code=None, param=None, headers=None):
    request = httpx2.Request("POST", URL)
    response = httpx2.Response(status, request=request, headers=headers or {})
    body = {k: v for k, v in (("code", code), ("param", param)) if v} or None
    return cls(LEAKY, response=response, body=body)


class Clock:
    """``time.monotonic`` that only ``time.sleep`` advances."""

    def __init__(self) -> None:
        self.now = 1_000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def report_dir(monkeypatch, tmp_path) -> Path:
    """Run files and reports go to ``tmp_path`` rather than ./reports."""
    monkeypatch.setattr(bulk, "REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(bulk_plan, "REPORT_DIR_DEFAULT", str(tmp_path))
    return tmp_path


@pytest.fixture
def clock(monkeypatch) -> Clock:
    c = Clock()
    monkeypatch.setattr(time, "monotonic", c.monotonic)
    monkeypatch.setattr(time, "sleep", c.sleep)
    return c


def _fn(monkeypatch, dim: int = 3, **init) -> bulk_embedding.openai_bulk_embedding:
    monkeypatch.setattr(bulk_embedding, "DIM", dim)
    fn = bulk_embedding.openai_bulk_embedding(**init)
    fn._enc = FakeEncoding()
    fn._client = _Embeddings()
    return fn


def _rows(out: pa.Array) -> list[dict]:
    return out.to_pylist()


# --- packaging ----------------------------------------------------------------------


def test_bulk_packaging_ships_tokenizer_and_diagnostic_schema(cfg) -> None:
    d = bulk_embedding.build_openai_bulk_embedding_udf(cfg)
    rr = d.registration_request
    assert output_fields(d) == list(bulk_embedding.BULK_OUTPUT_COLUMNS)
    assert set(rr.runtime.environment.packages) == {
        "openai==3.46.0",
        "tiktoken==0.14.0",
    }
    assert rr.runtime.env["TIKTOKEN_CACHE_DIR"] == "/run/lance/work/tiktoken_cache"
    assert "OPENAI_API_KEY" not in rr.runtime.env
    assert rr.runtime.gpu is None
    assert [f.name for f in rr.signature.initialization] == [
        "model",
        "instances",
        "tpm",
        "rpm",
        "max_concurrency",
    ]
    src = base64.b64decode(rr.artifact.content.data).decode()
    ns: dict = {}
    exec(compile(src, "<udf>", "exec"), ns)
    shipped = ns["openai_bulk_embedding"]()
    assert shipped._type() == pa.struct(list(bulk_embedding.bulk_embedding_schema()))

    small = bulk_embedding.build_openai_bulk_embedding_udf(cfg, dim=8)
    first = small.registration_request.signature.output.fields[0]
    assert first.arrow_type == "fixed_size_list<float32, 8>"
    small_src = base64.b64decode(small.registration_request.artifact.content.data)
    assert b"DIM = 8" in small_src
    assert bulk_embedding.DIM == 1536  # restored


def test_bulk_initialization_omits_defaults() -> None:
    assert bulk_embedding.bulk_embedding_initialization() == {}
    assert bulk_embedding.bulk_embedding_initialization(
        model="m", instances=5, tpm=0, rpm=3000, max_concurrency=2
    ) == {"model": "m", "instances": 5, "rpm": 3000, "max_concurrency": 2}


# --- the body -------------------------------------------------------------------------


def test_bulk_body_embeds_counts_tokens_and_records_the_batch(monkeypatch) -> None:
    fn = _fn(monkeypatch)
    rows = _rows(fn(pa.array(["ab", None, "  ", "abcd"])))
    assert [r["embedding"] for r in rows] == [
        [2.0] * 3,
        [0.0] * 3,
        [0.0] * 3,
        [4.0] * 3,
    ]
    assert [r["token_count"] for r in rows] == [2, 0, 0, 4]
    assert [r["embed_status"] for r in rows] == ["ok", "empty", "empty", "ok"]
    batch = {k: rows[0][k] for k in bulk_plan.BATCH_COLUMNS}
    assert all({k: r[k] for k in bulk_plan.BATCH_COLUMNS} == batch for r in rows)
    assert batch["batch_rows"] == 4
    assert batch["batch_tokens"] == 6
    assert batch["batch_requests"] == 1
    assert batch["batch_retries"] == 0
    assert batch["rl_min_remaining_tokens"] == -1  # no headers seen
    assert batch["batch_id"].endswith("/1")
    assert fn._client.calls == [[[97, 98], [97, 98, 99, 100]]]  # token ids, not text
    assert fn._enc.calls == [["ab", "abcd"]]
    again = _rows(fn(pa.array(["x"])))
    assert again[0]["batch_id"].endswith("/2")
    assert bulk_plan.instance_of(again[0]["batch_id"]) == bulk_plan.instance_of(
        batch["batch_id"]
    )


def test_bulk_body_truncates_long_inputs_but_counts_every_token(monkeypatch) -> None:
    fn = _fn(monkeypatch)
    monkeypatch.setattr(bulk_embedding, "MAX_INPUT_TOKENS", 5)
    (row,) = _rows(fn(pa.array(["abcdefgh"])))
    assert row["token_count"] == 8
    assert row["embed_status"] == "truncated"
    assert row["batch_tokens"] == 5
    assert fn._client.calls == [[[97, 98, 99, 100, 101]]]


def test_bulk_pack_respects_input_count_and_token_caps(monkeypatch) -> None:
    fn = bulk_embedding.openai_bulk_embedding()
    monkeypatch.setattr(bulk_embedding, "MAX_INPUTS", 2)
    monkeypatch.setattr(bulk_embedding, "MAX_REQUEST_TOKENS", 5)
    todo = [(0, [1, 1]), (1, [1, 1]), (2, [1, 1]), (3, [1] * 4), (4, [1])]
    assert [[p for p, _ in c] for c in fn._pack(todo)] == [[0, 1], [2], [3, 4]]
    assert fn._pack([]) == []


def test_bulk_request_cap_follows_the_instance_share() -> None:
    alone = bulk_embedding.openai_bulk_embedding(instances=1, tpm=1_000_000)
    assert alone._request_cap() == 300_000
    crowded = bulk_embedding.openai_bulk_embedding(instances=100, tpm=1_000_000)
    assert crowded._request_cap() == 8_500
    tiny = bulk_embedding.openai_bulk_embedding(instances=1000, tpm=1_000_000)
    assert tiny._request_cap() == 8_191  # one full input always fits


def test_bulk_bisects_to_the_one_rejected_row(monkeypatch) -> None:
    fn = _fn(monkeypatch)
    rows = _rows(fn(pa.array(["ok", "!bad", "fine"])))
    assert [r["embed_status"] for r in rows] == ["ok", "rejected", "ok"]
    assert rows[1]["embedding"] == [0.0] * 3
    assert rows[2]["embedding"] == [4.0] * 3
    assert len(fn._client.calls) == 5  # whole, left, right, then right split


def test_bulk_whole_batch_rejected_twice_fails(monkeypatch) -> None:
    fn = _fn(monkeypatch)
    with pytest.raises(RuntimeError, match="rejected 2 rows in a row"):
        fn(pa.array(["!a", "!b"]))


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (_error(openai.BadRequestError, 400, param="dimensions"), "'dimensions'"),
        (_error(openai.PermissionDeniedError, 403), "openai-setup"),
        (_error(openai.RateLimitError, 429, code="insufficient_quota"), "openai-setup"),
    ],
)
def test_bulk_request_and_account_errors_fail_at_once(
    monkeypatch, error, match
) -> None:
    fn = _fn(monkeypatch)
    fn._client = _Embeddings(errors=[error])
    with pytest.raises(RuntimeError, match=match) as excinfo:
        fn(pa.array(["x", "y"]))
    assert "Incorrect" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None


def test_bulk_retries_a_429_after_retry_after(monkeypatch, clock) -> None:
    fn = _fn(monkeypatch)
    limited = _error(openai.RateLimitError, 429, headers={"retry-after-ms": "250"})
    fn._client = _Embeddings(errors=[limited])
    (row,) = _rows(fn(pa.array(["ab"])))
    assert row["embed_status"] == "ok"
    assert row["batch_retries"] == 1
    assert row["batch_requests"] == 1
    assert row["batch_wait_ms"] >= 250
    assert 0.25 in clock.sleeps


def test_bulk_gives_up_after_the_retries_without_echoing_openai(
    monkeypatch, clock
) -> None:
    fn = _fn(monkeypatch)
    monkeypatch.setattr(bulk_embedding, "MAX_RETRIES", 2)
    errors = [_error(openai.InternalServerError, 500) for _ in range(3)]
    fn._client = _Embeddings(errors=errors)
    with pytest.raises(RuntimeError, match="after 2 retries") as excinfo:
        fn(pa.array(["ab"]))
    assert "Incorrect" not in str(excinfo.value)
    assert len(clock.sleeps) == 2


def test_bulk_retry_delay_prefers_openai_headers(monkeypatch) -> None:
    fn = bulk_embedding.openai_bulk_embedding()
    assert (
        fn._retry_delay(
            _error(openai.RateLimitError, 429, headers={"retry-after": "3"}), 0
        )
        == 3
    )
    reset = _error(
        openai.RateLimitError, 429, headers={"x-ratelimit-reset-tokens": "1.5s"}
    )
    assert fn._retry_delay(reset, 0) == 1.5
    monkeypatch.setattr("random.uniform", lambda lo, hi: hi)
    assert (
        fn._retry_delay(
            openai.APIConnectionError(request=httpx2.Request("POST", URL)), 3
        )
        == 8.0
    )


def test_bulk_learns_the_account_limit_from_headers(monkeypatch) -> None:
    fn = _fn(monkeypatch)
    fn._client = _Embeddings(
        headers={
            "x-ratelimit-limit-tokens": "5000000",
            "x-ratelimit-limit-requests": "5000",
            "x-ratelimit-remaining-tokens": "4999000",
            "x-ratelimit-reset-tokens": "12ms",
        }
    )
    (row,) = _rows(fn(pa.array(["ab"])))
    assert row["rl_limit_tpm"] == 5_000_000
    assert row["rl_min_remaining_tokens"] == 4_999_000
    assert fn._account_tpm() == 5_000_000 and fn._account_rpm() == 5_000
    capped = bulk_embedding.openai_bulk_embedding(tpm=1_000_000)
    capped._limit_tpm = 5_000_000
    assert capped._account_tpm() == 1_000_000


def _headers(limit=10_000_000, remaining=10_000_000, rpm=10_000, remaining_r=10_000):
    return {
        "x-ratelimit-limit-tokens": str(limit),
        "x-ratelimit-remaining-tokens": str(remaining),
        "x-ratelimit-limit-requests": str(rpm),
        "x-ratelimit-remaining-requests": str(remaining_r),
    }


def test_bulk_lone_instance_uses_the_headroom_openai_reports(clock) -> None:
    fn = bulk_embedding.openai_bulk_embedding(instances=16)
    fn._setup()
    fn._observe(_headers())
    # Each 300k request needs 1.5M reserve + 16 x 300k free: 13 fit before the
    # level (10M - 13 x 300k = 6.1M) drops under 6.3M. The fixed share
    # (10M x 85% / 16 per minute) would hold it to about 1.8 requests a minute.
    assert [fn._acquire(300_000) for _ in range(13)] == [0.0] * 13
    assert fn._acquire(300_000) > 0  # the 14th waits for OpenAI's bucket to refill


def test_bulk_waits_for_openai_to_refill_near_the_reserve(clock) -> None:
    fn = bulk_embedding.openai_bulk_embedding(instances=16)
    fn._setup()
    fn._observe(_headers(remaining=2_000_000))
    # Needs 1.5M reserve + 16 x 100k claim = 3.1M; has 2M; refills 166,667/s.
    assert fn._acquire(100_000) == pytest.approx(6.6, abs=0.05)
    fn._observe(_headers(remaining_r=10))
    # Requests: 1,500 reserve + 16 claimed > 10 left; refills 166.7/s.
    # (The limiter sleeps at least 50 ms a step, so allow one extra step.)
    assert fn._acquire(1) == pytest.approx((1_500 + 16 - 10) / (10_000 / 60), abs=0.1)


def test_bulk_tiny_limits_still_send_once_openai_is_full(clock) -> None:
    fn = bulk_embedding.openai_bulk_embedding(instances=1000)
    fn._setup()
    fn._observe(_headers(limit=100_000, remaining=100_000))
    assert fn._acquire(8_191) == 0.0  # the claim is capped at the 85% headroom


def test_bulk_tpm_below_the_account_keeps_the_fixed_share(clock) -> None:
    fn = bulk_embedding.openai_bulk_embedding(instances=1, tpm=60_000)
    fn._setup()
    fn._observe(_headers())
    assert not fn._follows_headers()
    fn._tokens = 0.0
    # The fixed share: 51k per minute, so 8,500 tokens take 10 s to refill.
    assert fn._acquire(8_500) == pytest.approx(10.0, abs=0.1)
    plain = bulk_embedding.openai_bulk_embedding()
    assert not plain._follows_headers()  # no header yet


def test_bulk_rpm_below_the_account_keeps_the_fixed_share(clock) -> None:
    fn = bulk_embedding.openai_bulk_embedding(instances=1, rpm=60)
    fn._setup()
    fn._observe(_headers(rpm=3000, remaining_r=3000))
    assert not fn._follows_headers()
    # 60 x 85% = 51 requests a minute: the bucket starts full, then they wait.
    waits = [fn._acquire(10) for _ in range(53)]
    assert waits[:51] == [0.0] * 51 and waits[52] > 0
    # Without a cap of its own it follows OpenAI's headroom.
    free = bulk_embedding.openai_bulk_embedding(instances=1)
    free._setup()
    free._observe(_headers(rpm=3000, remaining_r=3000))
    assert free._follows_headers()


def test_bulk_acquire_waits_for_the_bucket_to_refill(clock) -> None:
    fn = bulk_embedding.openai_bulk_embedding(instances=1, tpm=100_000, rpm=6000)
    fn._setup()
    fn._tokens = 0.0
    waited = fn._acquire(8_500)  # 10% of the 85k-per-minute share = 6 s
    assert waited == pytest.approx(6.0, abs=0.1)
    big = bulk_embedding.openai_bulk_embedding(instances=1, tpm=10_000)
    big._setup()
    assert big._acquire(50_000) == 0.0  # larger than the bucket: sent once it is full
    assert big._tokens < 0


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("6m0s", 360.0), ("1.5s", 1.5), ("20ms", 0.02), ("1h2m", 3720.0), ("", 0.0)],
)
def test_bulk_reads_openai_reset_durations(text, seconds) -> None:
    assert bulk_embedding.openai_bulk_embedding._duration_s(text) == pytest.approx(
        seconds
    )


def test_bulk_missing_tokenizer_fails_before_sending(monkeypatch) -> None:
    monkeypatch.setattr(bulk_embedding, "DIM", 2)
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    fn = bulk_embedding.openai_bulk_embedding()
    fn._client = _Embeddings()
    with pytest.raises(RuntimeError, match=r"openaipublic\.blob\.core\.windows\.net"):
        fn(pa.array(["x"]))
    assert fn._client.calls == []


def test_bulk_short_response_fails_instead_of_zeroing(monkeypatch) -> None:
    fn = _fn(monkeypatch)
    fn._client = _Embeddings(short=True)
    with pytest.raises(RuntimeError, match="returned 1 embeddings for 2 inputs"):
        fn(pa.array(["a", "b"]))


def test_bulk_close_releases_the_client(monkeypatch) -> None:
    fn = _fn(monkeypatch)
    fn.close()
    assert fn._client is None and fn._enc is None


# --- planning -------------------------------------------------------------------------


def test_plan_sizes_calls_and_shares_to_the_cluster() -> None:
    plan = bulk_plan.plan_refresh(rows=10_000, est_tokens=10_000_000, workers=5)
    assert plan.instances == 5
    assert plan.batch_size == 1_000
    assert plan.share_tpm == 170_000 and plan.request_token_cap == 170_000
    assert plan.share_rpm == 510
    assert plan.predicted_s == pytest.approx(10_000_000 / 850_000 * 60 + 6, abs=0.1)
    assert plan.refresh_options() == {
        "batch_size": 1_000,
        "max_executor_processes_per_worker": 1,
    }
    assert plan.as_dict()["refresh_options"]["batch_size"] == 1_000
    assert "assumed" in plan.limits_source
    assert (
        bulk_plan.plan_refresh(rows=100_000, est_tokens=0, workers=5).batch_size == 2048
    )
    assert bulk_plan.plan_refresh(rows=50, est_tokens=0, workers=5).batch_size == 256
    fast = bulk_plan.plan_refresh(
        rows=10_000, est_tokens=10_000_000, workers=5, tpm=10_000_000, rpm=10_000
    )
    assert fast.request_token_cap == 300_000
    assert fast.limits_source == "--tpm/--rpm"
    assert fast.est_requests == 34


def test_cluster_profile_follows_recent_refreshes() -> None:
    assert bulk_plan.cluster_profile(FakeConn(), instances=7).as_dict()["source"] == (
        "--instances"
    )
    jobs = [
        FakeJob("a", result={"summary": {"workers_launched": 5}}, creation_ms=1),
        FakeJob("b", result={"summary": {"workers_launched": 8}}, creation_ms=2),
        FakeJob("c", job_type="create_function", creation_ms=3),
        FakeJob("d", state="failed", result={"summary": {"workers_launched": 50}}),
    ]
    profile = bulk_plan.cluster_profile(FakeConn(jobs=jobs))
    assert (profile.workers, profile.source, profile.jobs_seen) == (8, "recent jobs", 2)
    empty = bulk_plan.cluster_profile(FakeConn())
    assert (empty.workers, empty.source) == (bulk_plan.DEFAULT_WORKERS, "default")


def test_cluster_profile_survives_an_unreadable_catalog() -> None:
    class Broken(FakeConn):
        def list_jobs(self):
            raise RuntimeError("down")

        def list_gpu_classes(self):
            raise RuntimeError("down")

    assert bulk_plan.cluster_profile(Broken()).source == "default"

    class Gpu(FakeConn):
        def list_gpu_classes(self):
            return [SimpleNamespace(name="default", cpu_millis=2000, memory_bytes=1)]

        def list_jobs(self):
            return [FakeJobInfo("gone", "t", state="finished")]

    profile = bulk_plan.cluster_profile(Gpu())
    assert profile.gpu_classes[0]["cpu_millis"] == 2000
    assert profile.source == "default"


# --- diagnostics ----------------------------------------------------------------------


def test_scheduling_breakdown_orders_the_phases() -> None:
    marks = jobs_mod.lifecycle_marks(_events())
    assert marks == {
        "queued_at_millis": CREATION + 942,
        "execution_started_at_millis": CREATION + 1_281,
    }
    phases = jobs_mod.scheduling_breakdown(SUMMARY, CREATION, marks)
    assert [p["phase"] for p in phases] == [
        "admission",
        "queue wait",
        "supervisor start",
        "planning",
        "worker launch",
        "worker cold start",
        "dispatch",
        "execution",
        "publish",
        "finalize",
    ]
    total = sum(p["seconds"] for p in phases)
    assert total == pytest.approx((SUMMARY["finished_at_millis"] - CREATION) / 1000)
    assert phases[5]["seconds"] == pytest.approx(1.251)  # worker cold start
    sparse = jobs_mod.scheduling_breakdown(
        {"finished_at_millis": CREATION + 10}, CREATION
    )
    assert sparse == [
        {
            "phase": "finalize",
            "start_ms": CREATION,
            "end_ms": CREATION + 10,
            "seconds": 0.01,
        }
    ]
    skewed = jobs_mod.scheduling_breakdown(
        {"planned_at_millis": CREATION + 5, "finished_at_millis": CREATION + 1}, None
    )
    assert skewed[0]["seconds"] == 0.0  # clock skew counts as zero, never negative


def test_split_records_executor_processes_and_decisions() -> None:
    (split,) = jobs_mod.split_records(_events())
    assert split["worker_id"] == "function-worker-a"
    assert split["rows"] == 10 and split["batches"] == 2
    assert split["slot_wait_ms"] == 1733
    assert split["batch_latency_max_ms"] == pytest.approx(1385.916)
    assert split["cpu_utilization"] == 0.43
    assert jobs_mod.executor_processes(_events()) == 1
    assert jobs_mod.executor_processes([]) is None
    (decision,) = jobs_mod.resource_decisions(_events())
    assert decision["action"] == "reap_job" and decision["worker_count"] == 0
    assert jobs_mod.result_summary({"summary": SUMMARY})["splits"] == 20
    assert jobs_mod.result_summary(json.dumps({"summary": {"a": 1}})) == {"a": 1}
    assert jobs_mod.result_summary("not json") == {}
    assert jobs_mod.result_summary(None) == {}


def test_wait_for_job_samples_progress() -> None:
    log: list[dict] = []
    job = FakeJob(
        transitions=["running", "running", "finished"],
        progress=[{"phase": "running", "rows_computed": 1}, {"phase": "done"}],
    )
    jobs_mod.wait_for_job(job, timeout=timedelta(seconds=5), poll_s=0, progress_log=log)
    assert [entry["phase"] for entry in log] == ["running", "done"]
    assert all(isinstance(entry["client_ms"], int) for entry in log)
    quiet: list[dict] = []
    jobs_mod.sample_progress(FakeJob(), quiet)  # no progress() support
    jobs_mod.sample_progress(SimpleNamespace(progress=lambda: 1 / 0), quiet)
    assert quiet == []


def test_add_function_column_passes_refresh_options_and_times_phases(cfg) -> None:
    table = FakeTable("fe_examples_t", [{"text": "a"}, {"text": None}])
    conn = FakeConn({"fe_examples_t": table})
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name="fe_examples_t",
        udf_def=bulk_embedding.build_openai_bulk_embedding_udf(cfg),
        inputs={"text": "text"},
        output={c: c for c in bulk_embedding.BULK_OUTPUT_COLUMNS},
        refresh_options={"batch_size": 512, "max_executor_processes_per_worker": 1},
        progress_log=[],
        poll_s=0,
    )
    assert table.refresh_options[0] == {
        "batch_size": 512,
        "max_executor_processes_per_worker": 1,
    }
    assert set(out.timings) == {"register_s", "bind_s", "refresh_s"}
    assert isinstance(out.submitted_at_ms, int)


def test_batch_records_group_rows_by_batch() -> None:
    rows = [
        {
            "batch_id": "pod-b/9/1",
            "batch_started_ms": 20,
            "token_count": 3,
            "embed_status": "ok",
        },
        {
            "batch_id": "pod-a/7/1",
            "batch_started_ms": 10,
            "token_count": 2,
            "embed_status": "ok",
        },
        {
            "batch_id": "pod-a/7/1",
            "batch_started_ms": 10,
            "token_count": 0,
            "embed_status": "empty",
        },
        {"batch_id": None, "token_count": 1},
    ]
    first, second = bulk_plan.batch_records(rows)
    assert first["batch_id"] == "pod-a/7/1" and first["instance"] == "pod-a/7"
    assert first["row_tokens"] == 2
    assert first["statuses"] == {"ok": 1, "empty": 1}
    assert second["instance"] == "pod-b/9"


def test_token_norm_and_rate_summaries() -> None:
    stats = bulk_plan.token_stats([0, 10, 20, 30, 9000])
    assert stats["rows"] == 4 and stats["total"] == 9060
    assert stats["p50"] == 25 and stats["over_input_limit"] == 1
    assert sum(stats["histogram"]["counts"]) == 4
    assert bulk_plan.token_stats([])["mean"] is None
    assert bulk_plan.histogram([5, 5]) == {"edges": [5.0, 6.0], "counts": [2]}
    assert bulk_plan.percentile([], 0.5) is None
    norms = bulk_plan.norm_stats([[0.6, 0.8], [0.0, 0.0], None])
    assert norms == {"sampled": 2, "zero": 1, "min": 1.0, "max": 1.0, "mean": 1.0}
    rate = bulk_plan.rate_limit_summary(
        [
            {
                "rl_limit_tpm": 1_000_000,
                "rl_min_remaining_tokens": 50,
                "batch_retries": 2,
            },
            {"rl_limit_tpm": 0, "rl_min_remaining_tokens": -1, "batch_wait_ms": 7},
        ]
    )
    assert rate["learned_tpm"] == 1_000_000 and rate["min_remaining_tokens"] == 50
    assert rate["retries"] == 2 and rate["wait_ms"] == 7
    assert bulk_plan.preview("a  b\nc", 10) == "a b c"
    assert bulk_plan.preview("x" * 30, 10) == "x" * 9 + "…"


def test_run_files_round_trip_and_the_newest_wins(tmp_path) -> None:
    older = bulk_plan.write_json(tmp_path / "t_1.json", {"n": 1, "s": {1, 2}})
    newer = bulk_plan.write_json(tmp_path / "t_2.json", {"n": 2})
    bulk_plan.write_json(bulk_plan.ingest_path(tmp_path, "t"), {"rows": 3})
    import os

    os.utime(older, (1, 1))
    assert bulk_plan.latest_run(tmp_path) == newer
    assert bulk_plan.read_json(older)["s"] == [1, 2]
    (tmp_path / "list.json").write_text("[1]")
    with pytest.raises(ValueError, match="JSON object"):
        bulk_plan.read_json(tmp_path / "list.json")
    assert bulk_plan.latest_run(tmp_path / "missing") is None


# --- the steps --------------------------------------------------------------------------


def _source_rows(n: int) -> list[dict]:
    return [
        {
            "id": f"doc-{i}",
            "url": f"https://example.org/{i}",
            "text": ("word " * (250 + i)).strip(),
            "token_count": 250 + i,
            "score": 3.0,
            "language": "en",
        }
        for i in range(n)
    ]


def test_ingest_writes_the_table_and_its_sidecar(
    monkeypatch, cfg, tmp_path, report_dir
) -> None:
    conn = FakeConn()
    monkeypatch.setattr(bulk, "connect", lambda _cfg: conn)
    monkeypatch.setattr(
        bulk.fineweb_sample, "stream_rows", lambda *_a: iter(_source_rows(5))
    )
    monkeypatch.setattr(bulk, "INGEST_BATCH", 3)
    bulk.ingest_run(cfg, rows=4)
    table = conn.tables["fe_examples_openai_bulk_text"]
    assert table.count_rows() == 4
    assert set(table.rows[0]) == {"id", "url", "text", "language", "source_token_count"}
    sidecar = bulk_plan.read_json(tmp_path / "fe_examples_openai_bulk_text.ingest.json")
    assert sidecar["rows"] == 4 and sidecar["batches"] == 2
    assert sidecar["source_tokens"] == 250 + 251 + 252 + 253
    with pytest.raises(ValueError, match="between 1 and 100,000"):
        bulk.ingest_run(cfg, rows=100_001)
    monkeypatch.setattr(bulk.fineweb_sample, "stream_rows", lambda *_a: iter([]))
    with pytest.raises(RuntimeError, match="no rows"):
        bulk.ingest_run(cfg, rows=2)


class _BulkTable(FakeTable):
    """A table whose refresh fills the bulk Function's columns with plausible values."""

    def refresh_column_async(self, column, **options):
        job = super().refresh_column_async(column, **options)
        for i, row in enumerate(self.rows):
            n = len(row["text"] or "")
            row.update(
                embedding=[0.6, 0.8] if n else [0.0, 0.0],
                token_count=n,
                embed_status="ok" if n else "empty",
                batch_id=f"pod-a/7/{i // 2 + 1}",
                batch_started_ms=CREATION + 6_300 + 1_000 * (i // 2),
                batch_ms=900,
                batch_api_ms=800,
                batch_wait_ms=100,
                batch_rows=2,
                batch_tokens=40,
                batch_requests=1,
                batch_retries=0,
                rl_limit_tpm=1_000_000,
                rl_min_remaining_tokens=990_000,
            )
        return job


class _BulkConn(FakeConn):
    """Creates the per-run copy as a :class:`_BulkTable`, so its refresh fills values."""

    def create_table(self, name, data=None, **_):
        self.created.append(name)
        table = _BulkTable(name)
        if data is not None:
            table.add(data)
        self.tables[name] = table
        return table


def _bulk_conn(rows: int = 4) -> FakeConn:
    data = [
        {
            "id": f"d{i}",
            "url": "u",
            "text": "x" * (20 + i) if i else None,
            "language": "en",
            "source_token_count": 20 + i,
        }
        for i in range(rows)
    ]
    conn = _BulkConn(
        {
            "fe_examples_openai_bulk_text": FakeTable(
                "fe_examples_openai_bulk_text", data
            )
        }
    )
    conn.secrets[(("fe_examples",), "openai_api_key")] = "sk-test"
    conn.jobs["job-embedding"] = FakeJob(
        "job-embedding",
        creation_ms=CREATION,
        result={"rows_assigned": rows, "summary": SUMMARY},
        events_rows=_events(),
    )
    return conn


def test_embed_step_plans_refreshes_and_writes_a_run_file(
    monkeypatch, cfg, tmp_path, caplog, report_dir
) -> None:
    caplog.set_level(logging.INFO, logger="fe_examples")
    conn = _bulk_conn()
    monkeypatch.setattr(bulk, "connect", lambda _cfg: conn)
    bulk_plan.write_json(
        bulk_plan.ingest_path(tmp_path, "fe_examples_openai_bulk_text"), {"rows": 4}
    )
    bulk.embed_run(cfg, instances=3)
    table = conn.tables["fe_examples_openai_bulk_embed"]
    source = conn.tables["fe_examples_openai_bulk_text"]
    assert source.added_columns == []  # the source is never bound
    assert set(table.rows[0]) >= {"id", "text", "source_token_count", "embedding"}
    assert table.refresh_options[0] == {
        "batch_size": 256,
        "max_executor_processes_per_worker": 1,
    }
    assert table.add_options[0] == {"auto_refresh_enabled": False}
    path = bulk_plan.latest_run(tmp_path)
    run = bulk_plan.read_json(path)
    assert run["plan"]["instances"] == 3 and run["cluster"]["source"] == "--instances"
    assert run["estimate"]["rows"] == 4
    assert run["ingest"] == {"rows": 4}
    assert run["job"]["summary"]["splits"] == 20
    assert run["job"]["scheduling"][0]["phase"] == "admission"
    assert len(run["job"]["splits"]) == 1
    assert [b["batch_id"] for b in run["batches"]] == ["pod-a/7/1", "pod-a/7/2"]
    assert run["content"]["status_counts"] == {"empty": 1, "ok": 3}
    assert run["content"]["tokens_sent"] == 21 + 22 + 23
    assert run["content"]["norms"]["zero"] == 1
    assert run["rate_limits"]["learned_tpm"] == 1_000_000
    assert run["refresh"]["function"].startswith("openai_bulk_embedding@")
    assert run["job"]["ours"] is True
    assert [r["job_id"] for r in run["related_jobs"]] == ["job-embedding"]
    assert "run diagnostics ->" in caplog.text

    # The run renders.
    bulk_report.report_run(cfg, run_json=str(path))
    assert len(PdfReader(path.with_suffix(".pdf")).pages) == 1


def test_embed_step_needs_the_ingested_table(monkeypatch, cfg, report_dir) -> None:
    monkeypatch.setattr(bulk, "connect", lambda _cfg: FakeConn())
    with pytest.raises(ValueError, match="openai-bulk-ingest"):
        bulk.embed_run(cfg)


def test_embed_step_writes_a_run_file_when_the_job_is_gone(
    monkeypatch, cfg, tmp_path, caplog, report_dir
) -> None:
    conn = _bulk_conn()
    conn.jobs.clear()
    monkeypatch.setattr(bulk, "connect", lambda _cfg: conn)

    def failing(*_a, **_k):
        raise RuntimeError("search down")

    monkeypatch.setattr(bulk, "similarity_demo", failing)
    bulk.embed_run(cfg)
    run = bulk_plan.read_json(bulk_plan.latest_run(tmp_path))
    assert run["job"] == {"job_id": "job-embedding", "progress": [], "ours": False}
    assert run["related_jobs"] == []
    assert run["content"]["neighbours"] == []
    assert "could not reopen job" in caplog.text
    assert "similarity demo failed" in caplog.text


# --- the report ---------------------------------------------------------------------------


def _run() -> dict:
    batches = [
        {
            "batch_id": f"pod-{i % 2}/1/{i}",
            "instance": f"pod-{i % 2}/1",
            "batch_started_ms": CREATION + 6_500 + i * 400,
            "batch_ms": 2_000,
            "batch_wait_ms": 300,
            "batch_rows": 500,
            "batch_tokens": 400_000,
            "batch_requests": 2,
            "batch_retries": i % 3 == 0,
            "rl_limit_tpm": 5_000_000,
            "rl_min_remaining_tokens": 3_000_000,
        }
        for i in range(6)
    ]
    marks = jobs_mod.lifecycle_marks(_events())
    return {
        "generated_at": "2026-11-10T20:00:00+00:00",
        "params": {"model": "text-embedding-3-small", "input_column": "text"},
        "cluster": {"workers": 5, "source": "recent jobs"},
        "plan": {
            "instances": 5,
            "share_tpm": 170_000,
            "batch_size": 1_000,
            "predicted_s": 40,
            "account_tpm": 1_000_000,
        },
        "estimate": {"cost_usd": 0.05},
        "versions": {"lancedb": "0.42.0b9", "worker_openai": "openai==3.46.0"},
        "table": {"name": "fe_examples_openai_bulk_text", "version": 9},
        "refresh": {"function": "openai_bulk_embedding@1"},
        "job": {
            "job_id": "job-1",
            "creation_ms": CREATION,
            "summary": SUMMARY,
            "executor_processes": 1,
            "scheduling": jobs_mod.scheduling_breakdown(SUMMARY, CREATION, marks),
        },
        "batches": batches,
        "rate_limits": bulk_plan.rate_limit_summary(batches),
        "content": {
            "status_counts": {"ok": 2990, "empty": 10},
            "tokens": bulk_plan.token_stats([800 + i for i in range(3000)]),
            "tokens_sent": 2_400_000,
            "cost_usd": 0.048,
            "norms": {"sampled": 100, "min": 0.999, "max": 1.001},
            "neighbours": [
                {"text": "seed", "_distance": 0.0},
                {"text": "a page about photosynthesis", "_distance": 0.21},
            ],
        },
    }


def test_summarize_run_computes_the_headline_numbers() -> None:
    summary = bulk_report.summarize_run(_run())
    kpis = {label: (value, note) for label, value, note in summary["kpis"]}
    assert kpis["Rows embedded"] == ("2,990", "of 3,000 · 10 empty")
    assert kpis["Tokens sent"][0] == "2.4M"
    assert kpis["Cost"] == ("$0.0480", "estimate $0.0500")
    assert kpis["Scheduling"][0] == "6.2s"
    assert kpis["Retries"][0] == "2"
    assert summary["throughput"]["limit_tpm"] == 5_000_000
    assert summary["throughput"]["peak_tpm"] > 0
    assert {p["group"] for p in summary["phases"]} == {
        "scheduling",
        "execution",
        "commit",
    }
    assert summary["instances"] == ["pod-0/1", "pod-1/1"]
    assert "photosynthesis" in " ".join(summary["footer"])


def test_summarize_run_tolerates_an_empty_run() -> None:
    summary = bulk_report.summarize_run({})
    assert summary["bars"] == [] and summary["phases"] == []
    assert summary["throughput"]["t_s"] == []


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.4, "400ms"),
        (6.25, "6.2s"),
        (592, "9m 52s"),
        (599.6, "10m 0s"),
        (3840, "1h 4m"),
        (None, "-"),
    ],
)
def test_fmt_duration(value, text) -> None:
    assert bulk_report.fmt_duration(value) == text


def test_compact_and_money_formats() -> None:
    assert bulk_report.fmt_compact(10_200_000) == "10.2M"
    assert bulk_report.fmt_compact(1_000_000) == "1M"
    assert bulk_report.fmt_compact(512) == "512"
    assert bulk_report.fmt_compact(None) == "-"
    assert bulk_report.fmt_money(2.5) == "$2.50"
    assert bulk_report.fmt_money(None) == "-"


def test_render_pdf_is_one_page_even_without_data(tmp_path) -> None:
    for name, run in (("full", _run()), ("empty", {})):
        path = bulk_report.render_pdf(
            bulk_report.summarize_run(run), tmp_path / f"{name}.pdf"
        )
        assert len(PdfReader(path).pages) == 1


def test_long_run_uses_a_sliding_minute_for_the_peak(tmp_path) -> None:
    run = _run()
    run["batches"] = [
        dict(b, batch_started_ms=CREATION + 6_000 + i * 10_000, batch_ms=9_000)
        for i, b in enumerate(run["batches"] * 5)
    ]
    run["batches"] += [
        dict(run["batches"][0], instance=f"pod-{i}/1") for i in range(30)
    ]
    summary = bulk_report.summarize_run(run)
    assert summary["throughput"]["peak_tpm"] > 0
    assert (
        len(PdfReader(bulk_report.render_pdf(summary, tmp_path / "long.pdf")).pages)
        == 1
    )


def test_report_run_needs_a_run_file(cfg, tmp_path, report_dir) -> None:
    with pytest.raises(FileNotFoundError, match="openai-bulk-embed"):
        bulk_report.report_run(cfg)
    path = bulk_plan.write_json(tmp_path / "r.json", _run())
    bulk_report.report_run(cfg)  # the newest run, rendered beside it
    assert (tmp_path / "r.pdf").exists() and path.exists()
    other = bulk_plan.write_json(tmp_path / "sub" / "o.json", _run())
    bulk_report.report_run(cfg, run_json=str(other))
    assert (tmp_path / "sub" / "o.pdf").exists()


def test_pending_tokens_without_the_source_count() -> None:
    table = FakeTable("t", [{"text": "a"}, {"text": "b"}])
    assert bulk._pending_tokens(table, "embedding") == (2, 0)
    counted = FakeTable("t", [{"text": "a", "source_token_count": 3}])
    assert bulk._pending_tokens(counted, "embedding") == (1, 3)


def test_refresh_jobs_reports_the_job_that_did_the_work() -> None:
    table = "fe_examples_openai_bulk_text"
    ours = FakeJob("ours", creation_ms=2_000, result={"rows_assigned": 0})
    auto = FakeJob(
        "auto",
        creation_ms=1_900,
        spec={"automatic": {"columns": ["embedding"]}},
        result={"rows_assigned": 10, "summary": {"workers_launched": 16}},
    )
    stale = FakeJob("stale", creation_ms=10, result={"rows_assigned": 99})
    other = FakeJob("other", creation_ms=2_000, result={"rows_assigned": 50})
    conn = FakeConn(
        jobs=[ours, auto, stale, other],
        job_tables={"ours": table, "auto": table, "stale": table, "other": "elsewhere"},
    )
    job, related = bulk_plan.refresh_jobs(conn, table, since_ms=6_000, ours="ours")
    assert job is auto
    assert [(r["job_id"], r["automatic"], r["rows_assigned"]) for r in related] == [
        ("auto", True, 10),
        ("ours", False, 0),
    ]
    assert related[0]["workers_launched"] == 16
    tie, _ = bulk_plan.refresh_jobs(
        FakeConn(jobs=[FakeJob("ours", result={"rows_assigned": 3})]),
        table,
        since_ms=0,
        ours="ours",
    )
    assert (
        tie is not None and tie.id() == "ours"
    )  # found by id when the listing misses it
    assert bulk_plan.refresh_jobs(FakeConn(), table, since_ms=0, ours="gone") == (
        None,
        [],
    )


def test_refresh_jobs_survives_an_unreadable_listing() -> None:
    class Broken(FakeConn):
        def list_jobs(self):
            raise RuntimeError("down")

    conn = Broken(jobs=[FakeJob("ours", result=refresh_result(assigned=4))])
    job, related = bulk_plan.refresh_jobs(conn, "t", since_ms=0, ours="ours")
    assert job is not None and related[0]["rows_assigned"] == 4


def test_bulk_instances_in_one_sandbox_get_distinct_batch_ids(monkeypatch) -> None:
    first, second = _fn(monkeypatch), _fn(monkeypatch)
    a = _rows(first(pa.array(["ab"])))[0]["batch_id"]
    b = _rows(second(pa.array(["ab"])))[0]["batch_id"]
    assert a != b and a.endswith("/1") and b.endswith("/1")
    assert bulk_plan.instance_of(a) != bulk_plan.instance_of(b)


def test_add_function_column_passes_auto_refresh_to_the_binding(cfg) -> None:
    table = FakeTable("fe_examples_t", [{"text": "a"}])
    conn = FakeConn({"fe_examples_t": table})
    add_function_column(
        conn=conn,
        cfg=cfg,
        table_name="fe_examples_t",
        udf_def=bulk_embedding.build_openai_bulk_embedding_udf(cfg),
        inputs={"text": "text"},
        output={c: c for c in bulk_embedding.BULK_OUTPUT_COLUMNS},
        auto_refresh=False,
        poll_s=0,
    )
    assert table.add_options == [{"auto_refresh_enabled": False}]


def test_every_embed_run_starts_from_a_fresh_copy(
    monkeypatch, cfg, tmp_path, report_dir
) -> None:
    conn = _bulk_conn()
    monkeypatch.setattr(bulk, "connect", lambda _cfg: conn)
    bulk.embed_run(cfg, search_demo=False)
    first = conn.tables["fe_examples_openai_bulk_embed"]
    bulk.embed_run(cfg, search_demo=False)
    second = conn.tables["fe_examples_openai_bulk_embed"]
    assert second is not first  # replaced, not refreshed incrementally
    assert conn.created.count("fe_examples_openai_bulk_embed") == 2
    assert conn.dropped.count("fe_examples_openai_bulk_embed") == 1  # by the second
    assert second.add_options == [{"auto_refresh_enabled": False}]
    assert second.refreshed == ["embedding"]
    run = bulk_plan.read_json(bulk_plan.latest_run(tmp_path))
    assert run["refresh"]["fresh_copy"] is True
    assert run["refresh"]["auto_refresh_enabled"] is False
    assert run["refresh"]["automatic_jobs"] == []
    assert run["client_timings"]["copy_s"] >= 0


def test_fresh_copy_needs_a_plain_text_column() -> None:
    conn = _bulk_conn()
    with pytest.raises(ValueError, match="no plain column 'body'"):
        bulk._fresh_copy(
            conn,
            "fe_examples_openai_bulk_text",
            "fe_examples_openai_bulk_embed",
            "body",
        )


def test_embed_step_warns_when_an_automatic_refresh_ran(
    monkeypatch, cfg, tmp_path, caplog, report_dir
) -> None:
    conn = _bulk_conn()
    conn.jobs["auto"] = FakeJob(
        "auto",
        creation_ms=10**13,
        spec={"automatic": {"columns": ["embedding"]}},
        result={"rows_assigned": 0},
    )
    conn.job_tables["auto"] = "fe_examples_openai_bulk_embed"
    monkeypatch.setattr(bulk, "connect", lambda _cfg: conn)
    bulk.embed_run(cfg, search_demo=False)
    run = bulk_plan.read_json(bulk_plan.latest_run(tmp_path))
    assert run["refresh"]["automatic_jobs"] == ["auto"]
    assert run["job"]["ours"] is True  # ours did the work
    assert "turned automatic refresh off" in caplog.text


def test_short_instance_keeps_pod_and_tag() -> None:
    name = "function-worker-c9417953218f3133d3b876e2-9e7a6b7b51d0-3-h8xm2/1-ab12cd"
    assert bulk_report.short_instance(name) == "h8xm2/ab12cd"
    assert bulk_report.short_instance("pod-0/1") == "0/1"


def test_read_all_pages_through_the_table() -> None:
    table = FakeTable("t", [{"n": i, "e": None if i % 2 else 1} for i in range(25)])
    assert [r["n"] for r in bulk._read_all(table, ["n"], page=10)] == list(range(25))
    odd = bulk._read_all(table, ["n"], where="`e` IS NULL", page=4)
    assert [r["n"] for r in odd] == list(range(1, 25, 2))
    assert bulk._read_all(FakeTable("empty", []), ["n"]) == []


def test_throttled_share_never_exceeds_call_time() -> None:
    run = _run()
    for b in run["batches"]:
        b["batch_wait_ms"] = b["batch_ms"] * 4  # four threads all waiting
    kpis = {label: note for label, _, note in bulk_report.summarize_run(run)["kpis"]}
    assert kpis["Retries"] == "throttled 100% of batch time"

"""Tests for the shared job helpers (core/jobs.py).

They back the ``jobs`` CLI, the refresh helper and the TUI's Jobs pane, so
they are unit-tested here once rather than through each surface.
"""

from __future__ import annotations

import time
from datetime import timedelta

import pytest

from fe_examples.core import jobs
from tests._fakes import FakeFailure, FakeJob, FakeJobInfo


class _Enum:
    def __init__(self, value: str) -> None:
        self.value = value


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("running", "running"),
        ("RUNNING", "running"),
        ("IN_PROGRESS", "running"),
        ("Created", "running"),
        ("Queued", "running"),
        ("ClaimComplete", "running"),
        ("heartbeat", "running"),
        ("finished", "finished"),
        ("Succeeded", "finished"),
        ("DONE", "finished"),
        ("failed", "failed"),
        ("TIMED_OUT", "failed"),
        ("TimedOut", "failed"),
        ("timed-out", "failed"),
        ("Canceled", "cancelled"),
        ("cancelled", "cancelled"),
        ("Exploded", "exploded"),  # unknown spellings pass through lowercased
        (_Enum("FAILED"), "failed"),  # enum-like objects read their .value
        (None, "unknown"),
        ("", "unknown"),
    ],
)
def test_normalize_status(raw, expected):
    assert jobs.normalize_status(raw) == expected


def test_job_status_from_info_and_job():
    assert jobs.job_status(FakeJobInfo("j", "t", state="Succeeded")) == "finished"
    assert jobs.job_status(FakeJob("j", state="running")) == "running"
    # A Job whose only surface is status() is read through it.

    class _StatusOnly:
        state = None

        def status(self):
            return "TIMED_OUT"

    assert jobs.job_status(_StatusOnly()) == "failed"

    class _Broken:
        state = None

        def status(self):
            raise RuntimeError("no")

    assert jobs.job_status(_Broken()) == "unknown"
    assert jobs.is_terminal(FakeJob("j", state="failed"))
    assert not jobs.is_terminal(FakeJob("j", state="running"))


def test_refresh_status_re_reads_before_reporting():
    job = FakeJob("j", transitions=["running", "finished"])
    assert jobs.job_status(job) == "running"  # cached: never advances on its own
    assert jobs.refresh_status(job) == "finished"
    assert jobs.refresh_status(object()) == "unknown"  # no refresh(): cached path

    class _BrokenRefresh:
        state = "running"

        def refresh(self):
            raise RuntimeError("offline")

    assert jobs.refresh_status(_BrokenRefresh()) == "running"


def test_job_field_reads_methods_and_properties():
    """lancedb 0.43 ``Job`` fields are methods; ``JobInfo`` fields stay properties."""
    job = FakeJob("j", state="running", result={"rows_assigned": 3})
    assert callable(job.state)  # a bare getattr would hand back the bound method
    assert jobs.job_field(job, "state") == "running"
    assert jobs.job_field(job, "result") == {"rows_assigned": 3}
    assert jobs.job_field(FakeJobInfo("j", "t", state="queued"), "state") == "queued"
    assert jobs.job_field(object(), "state") is None

    class _Raises:
        def failure(self):
            raise RuntimeError("record not loaded")

    assert jobs.job_field(_Raises(), "failure") is None

    class _Attempt:  # a retried job: the selected attempt wins over the operation
        def id(self):
            return "op-1"

        def job_id(self):
            return "attempt-2"

    assert jobs.job_id(_Attempt()) == "attempt-2"


def test_identity_accessors_tolerate_bare_objects():
    bare = object()
    assert jobs.job_id(bare) == "-"
    assert jobs.job_type(bare) == "-"
    assert jobs.job_table(bare) == "-"
    assert jobs.job_table(bare, "t") == "t"
    assert jobs.job_target(bare) == "-"
    assert jobs.created_ms(bare) is None
    assert jobs.job_id(FakeJobInfo("abc", "t")) == "abc"
    assert jobs.job_id(FakeJob("xyz")) == "xyz"


def test_job_target_combines_table_and_spec_column():
    job = FakeJob("j", spec={"column": "embedding"})
    assert jobs.job_target(job, "fe_examples_images") == "fe_examples_images.embedding"
    assert jobs.job_target(job) == "embedding"
    assert jobs.job_column(FakeJob("j", spec={"columns": ["a", "b"]})) == "a"
    assert jobs.job_column(FakeJob("j", spec='{"column": "c"}')) == "c"
    assert jobs.job_column(FakeJob("j", spec="not json")) is None
    assert jobs.job_target(FakeJobInfo("j", "t")) == "t"


def test_format_ms_and_age_buckets():
    assert jobs.format_ms(None) == "-"
    assert jobs.format_ms(1_704_164_645_000) == "2024-01-02 03:04:05"
    now = 10_000_000_000
    assert jobs.age(FakeJob("j", creation_ms=now - 12_000), now_ms=now) == "12s"
    assert jobs.age(FakeJob("j", creation_ms=now - 3 * 60_000), now_ms=now) == "3m"
    assert jobs.age(FakeJob("j", creation_ms=now - 2 * 3_600_000), now_ms=now) == "2h"
    assert jobs.age(FakeJob("j", creation_ms=now - 5 * 86_400_000), now_ms=now) == "5d"
    assert jobs.age(FakeJob("j", creation_ms=now + 5_000), now_ms=now) == "0s"
    assert jobs.age(object(), now_ms=now) == "-"
    assert jobs.age(FakeJob("j")).endswith(("s", "m", "h", "d"))  # real clock


def test_sort_newest_first_puts_undated_last():
    old = FakeJobInfo("old", "t", created_at_millis=1_000)
    new = FakeJobInfo("new", "t", created_at_millis=9_000)
    undated = object()
    ordered = jobs.sort_newest_first([old, undated, new])
    assert [jobs.job_id(j) for j in ordered] == ["new", "old", "-"]


def test_status_counts_ranks_by_lifecycle_order():
    infos = [
        FakeJobInfo("a", "t", state="finished"),
        FakeJobInfo("b", "t", state="running"),
        FakeJobInfo("c", "t", state="finished"),
        FakeJobInfo("d", "t", state="weird"),
    ]
    assert jobs.status_counts(infos) == "1 running · 2 finished · 1 weird"
    assert jobs.status_counts([]) == ""


def test_progress_summary_from_result_events_or_empty():
    from tests._fakes import refresh_result

    done = FakeJob("j", result=refresh_result(assigned=10, failed=1, remaining=2))
    assert jobs.progress_summary(done) == (
        "rows_assigned 10 · rows_failed 1 · rows_remaining 2"
    )
    assert jobs.progress_summary(FakeJob("j", result={"rows_filled": 4})) == (
        "rows_filled 4"
    )
    events = [
        {"state": "claim_complete", "rows_processed": 100},
        {"state": "claim_complete", "rows_processed": 50},
        {"state": "heartbeat", "rows_processed": 999},
    ]
    running = FakeJob("j", state="running", events_rows=events)
    assert jobs.progress_summary(running, running.events(limit=None)) == (
        "claims 2 complete · 150 rows processed"
    )
    assert jobs.progress_summary(FakeJob("j", state="running")) == ""
    assert jobs.progress_summary(FakeJob("j", result={"unrelated": 1})) == ""


def test_format_failure_and_payload():
    assert jobs.format_failure(None) == ""
    assert jobs.format_failure("plain text") == "plain text"
    assert jobs.format_failure(FakeFailure("execute", "worker died", True)) == (
        "phase=execute retryable=True — worker died"
    )
    assert jobs.format_failure(FakeFailure(message="boom")) == "boom"
    assert jobs.format_payload(None) == ""
    assert jobs.format_payload({}) == ""
    assert jobs.format_payload('{"a": 1}') == '{\n  "a": 1\n}'
    assert jobs.format_payload("not json") == "not json"
    assert '"b": 2' in jobs.format_payload({"b": 2})
    from tests._fakes import refresh_result

    assert '"rows_assigned": 3' in jobs.format_payload(refresh_result(assigned=3))


def test_format_events_preferred_order_and_limit():
    rows = [
        {"zeta": 1, "state": "claim", "rows_processed": 0, "empty": None},
        {"state": "claim_complete", "rows_processed": 7, "alpha": {"k": "v"}},
        {"state": "finished"},
    ]
    lines = jobs.format_events(rows, None)
    assert lines == [
        "state=claim rows_processed=0 zeta=1",
        'state=claim_complete rows_processed=7 alpha={"k": "v"}',
        "state=finished",
    ]
    # ...and the same through a pa.Table, as job.events() returns it
    events = FakeJob("j", events_rows=rows[1:]).events(limit=None)
    assert jobs.format_events(events, 1) == ["state=finished"]
    assert jobs.format_events(events, None)[0].startswith("state=claim_complete")
    assert jobs.format_events(None) == []
    assert jobs.event_rows(rows) == rows  # plain lists pass through
    assert jobs.event_rows(object()) == []


def test_fetch_events_swallows_failures_and_passes_filter():
    class _NoEvents:
        def events(self, **_kw):
            raise NotImplementedError("remote only")

    assert jobs.fetch_events(_NoEvents()) is None
    assert jobs.fetch_events(object()) is None  # no events() at all

    job = FakeJob("j", events_rows=[{"state": "claim_complete"}, {"state": "x"}])
    table = jobs.fetch_events(job, limit=5, filter="state = 'claim_complete'")
    assert table.num_rows == 1
    assert job.events_calls == [{"limit": 5, "filter": "state = 'claim_complete'"}]


def test_format_detail_includes_everything_and_tolerates_a_bare_object():
    job = FakeJob(
        "job-9",
        state="failed",
        job_type="function_refresh",
        creation_ms=1_704_164_645_000,
        spec={"column": "embedding"},
        result={"rows_assigned": 3},
        failure=FakeFailure("execute", "ZeroDivisionError", False),
        events_rows=[{"state": "claim"}, {"state": "failed"}],
    )
    text = jobs.format_detail(
        job, job.events(limit=None), events_limit=1, table="fe_examples_t"
    )
    assert "job_id:   job-9" in text
    assert "state:    failed" in text
    assert "table:    fe_examples_t" in text
    assert "target:   fe_examples_t.embedding" in text
    assert "created:  2024-01-02 03:04:05" in text
    assert "spec:" in text and '"column": "embedding"' in text
    assert "result:" in text and '"rows_assigned": 3' in text
    assert "failure:  phase=execute retryable=False — ZeroDivisionError" in text
    assert "events (2 fetched, showing last 1; server caps at 1000" in text
    assert text.rstrip().endswith("state=failed")

    bare = jobs.format_detail(object(), events=[])
    assert "job_id:   -" in bare
    assert "state:    unknown" in bare
    assert "(none)" in bare
    assert "spec:" not in bare


def test_filter_jobs():
    infos = [
        FakeJobInfo("a", "t1", job_type="function_refresh", state="running"),
        FakeJobInfo("b", "t2", job_type="create_function", state="finished"),
        FakeJobInfo("c", "t1", job_type="function_refresh", state="failed"),
    ]
    assert [jobs.job_id(j) for j in jobs.filter_jobs(infos, table="t1")] == ["a", "c"]
    assert [
        jobs.job_id(j) for j in jobs.filter_jobs(infos, job_type_="create_function")
    ] == ["b"]
    assert [
        jobs.job_id(j) for j in jobs.filter_jobs(infos, statuses=["FINISHED", "failed"])
    ] == ["b", "c"]
    assert jobs.filter_jobs(infos) == infos


def test_format_labels():
    info = FakeJobInfo("job-1", "fe_examples_images", state="running")
    label = jobs.format_job_label(info)
    assert label.startswith("running   function_refresh")
    assert label.endswith("fe_examples_images")
    row = jobs.format_job_row(info)
    assert row.endswith("job-1")
    assert "1970-01-01 00:00:00" in row  # created_at_millis=0


def test_wait_for_job_polls_until_terminal(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: slept.append(s))
    job = FakeJob(
        "j",
        transitions=["running", "running", "running", "finished"],
        events_rows=[{"state": "claim_complete", "rows_processed": 5}],
    )
    seen: list[tuple[str, str]] = []
    result = jobs.wait_for_job(
        job,
        timeout=timedelta(minutes=1),
        poll_s=0.01,
        on_progress=lambda s, p: seen.append((s, p)),
    )
    assert result is None  # a unit-result job; wait() returned
    assert job.state() == "finished"
    assert len(slept) == 2  # two non-terminal polls (each one refresh()es)
    assert seen == [("running", "claims 1 complete · 5 rows processed")]
    assert job.wait_calls and job.wait_calls[0] is not None


def test_wait_for_job_times_out_when_never_terminal(monkeypatch):
    clock = {"t": 0.0}

    def _sleep(s: float) -> None:
        clock["t"] += max(s, 0.001)

    monkeypatch.setattr(time, "sleep", _sleep)
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])
    job = FakeJob("j", state="running")
    with pytest.raises(TimeoutError, match="still running"):
        jobs.wait_for_job(job, timeout=timedelta(seconds=0.05), poll_s=0.01)
    assert job.wait_calls == []  # never reached wait()

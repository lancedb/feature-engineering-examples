"""Tests for the ``jobs`` CLI (listing, describe, cancel, events, tail)."""

from __future__ import annotations

import time

import pytest
from typer.testing import CliRunner

from fe_examples.ops import _common, jobs
from tests._fakes import FakeConn, FakeFailure, FakeJob, patch_backend

runner = CliRunner()


def _conn() -> FakeConn:
    return FakeConn(
        jobs=[
            FakeJob(
                "run-1",
                state="running",
                creation_ms=1_704_164_645_000,
                spec={"column": "embedding"},
                events_rows=[{"state": "claim_complete", "rows_processed": 10}],
            ),
            FakeJob(
                "done-2",
                state="finished",
                creation_ms=1_704_164_600_000,
                result={"rows_assigned": 5},
            ),
            FakeJob(
                "fail-3",
                state="failed",
                job_type="create_function",
                creation_ms=1_704_164_700_000,
                failure=FakeFailure("bake", "pip failed", False),
            ),
        ],
        job_tables={"run-1": "fe_examples_images", "done-2": "fe_examples_pdfs"},
    )


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> FakeConn:
    fake = _conn()
    patch_backend(monkeypatch, _common, fake)
    return fake


def test_default_listing_shows_running_only(conn: FakeConn) -> None:
    result = runner.invoke(jobs.app, [])
    assert result.exit_code == 0, result.output
    assert "db_uri: db://test" in result.output
    assert "filter: running" in result.output
    assert "1 running · 1 finished · 1 failed" in result.output
    assert "run-1" in result.output
    assert "fe_examples_images" in result.output
    assert "done-2" not in result.output


def test_all_listing_is_newest_first(conn: FakeConn) -> None:
    result = runner.invoke(jobs.app, ["--all"])
    assert result.exit_code == 0, result.output
    lines = [
        line
        for line in result.output.splitlines()
        if line[:9].strip() in {"running", "finished", "failed"}
    ]
    assert [line.split()[-1] for line in lines] == ["fail-3", "run-1", "done-2"]


def test_filters_by_status_type_table_and_limit(conn: FakeConn) -> None:
    result = runner.invoke(jobs.app, ["--status", "FINISHED"])
    assert result.exit_code == 0, result.output
    assert "done-2" in result.output and "run-1" not in result.output

    result = runner.invoke(jobs.app, ["--all", "--type", "create_function"])
    assert result.exit_code == 0, result.output
    assert "fail-3" in result.output and "run-1" not in result.output

    result = runner.invoke(jobs.app, ["--all", "--table", "fe_examples_pdfs"])
    assert "done-2" in result.output and "fail-3" not in result.output

    result = runner.invoke(jobs.app, ["--all", "--limit", "1"])
    assert "showing: 1/3" in result.output
    assert "fail-3" in result.output and "run-1" not in result.output

    result = runner.invoke(jobs.app, ["--status", "bogus"])
    assert result.exit_code != 0


def test_empty_listing_hints_at_all(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeConn(jobs=[FakeJob("done", state="finished")])
    patch_backend(monkeypatch, _common, fake)
    result = runner.invoke(jobs.app, [])
    assert result.exit_code == 0, result.output
    assert "(no matching jobs)" in result.output
    assert "--all" in result.output

    patch_backend(monkeypatch, _common, FakeConn())
    result = runner.invoke(jobs.app, ["--all"])
    assert "(no matching jobs)" in result.output
    assert "hint" not in result.output


def test_describe_renders_detail_with_table_and_events(conn: FakeConn) -> None:
    result = runner.invoke(jobs.app, ["describe", "run-1"])
    assert result.exit_code == 0, result.output
    assert "job_id:   run-1" in result.output
    assert "table:    fe_examples_images" in result.output
    assert "target:   fe_examples_images.embedding" in result.output
    assert "state=claim_complete rows_processed=10" in result.output
    assert conn.jobs["run-1"].events_calls[-1]["limit"] == 1000

    result = runner.invoke(jobs.app, ["show", "fail-3", "--full-events"])
    assert result.exit_code == 0, result.output
    assert "failure:  phase=bake retryable=False — pip failed" in result.output
    assert conn.jobs["fail-3"].events_calls[-1]["limit"] is None


def test_describe_missing_job_exits_1(conn: FakeConn) -> None:
    result = runner.invoke(jobs.app, ["describe", "ghost"])
    assert result.exit_code == 1
    assert "job ghost not found on db://test" in result.output


def test_cancel_running_job_with_yes(conn: FakeConn) -> None:
    result = runner.invoke(jobs.app, ["cancel", "run-1", "--yes"])
    assert result.exit_code == 0, result.output
    assert conn.cancelled == ["run-1"]
    assert "cancelled job run-1" in result.output
    assert "state:    cancelled" in result.output


def test_cancel_confirms_and_kill_alias(conn: FakeConn) -> None:
    result = runner.invoke(jobs.app, ["kill", "run-1"], input="n\n")
    assert result.exit_code != 0
    assert conn.cancelled == []

    result = runner.invoke(jobs.app, ["kill", "run-1"], input="y\n")
    assert result.exit_code == 0, result.output
    assert "Cancel running job run-1 (fe_examples_images.embedding)?" in result.output
    assert conn.cancelled == ["run-1"]


def test_cancel_terminal_job_is_a_noop(conn: FakeConn) -> None:
    result = runner.invoke(jobs.app, ["cancel", "done-2", "-y"])
    assert result.exit_code == 0, result.output
    assert "already finished; nothing to cancel" in result.output
    assert conn.cancelled == []


def test_cancel_reports_server_refusal_and_missing(
    conn: FakeConn, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conn, "cancel_job", lambda _id: False)
    result = runner.invoke(jobs.app, ["cancel", "run-1", "-y"])
    assert result.exit_code == 1
    assert "did not cancel" in result.output

    result = runner.invoke(jobs.app, ["cancel", "ghost", "-y"])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_events_prints_rows_and_footer(conn: FakeConn) -> None:
    result = runner.invoke(
        jobs.app,
        ["events", "run-1", "--limit", "7", "--filter", "state = 'claim_complete'"],
    )
    assert result.exit_code == 0, result.output
    assert "state=claim_complete rows_processed=10" in result.output
    assert "1 event(s)" in result.output and "1000" in result.output
    assert conn.jobs["run-1"].events_calls[-1] == {
        "limit": 7,
        "filter": "state = 'claim_complete'",
    }

    result = runner.invoke(jobs.app, ["events", "done-2"])
    assert result.exit_code == 0, result.output
    assert "(no events)" in result.output


def test_tail_follows_until_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    job = FakeJob(
        "j",
        transitions=["running", "running", "finished"],
        events_rows=[{"state": "claim"}, {"state": "claim_complete"}],
        result={"rows_assigned": 2},
    )
    fake = FakeConn(jobs=[job], job_tables={"j": "fe_examples_t"})
    patch_backend(monkeypatch, _common, fake)
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: slept.append(s))

    result = runner.invoke(jobs.app, ["tail", "j", "--interval", "0.1"])
    assert result.exit_code == 0, result.output
    assert "tailing job j (fe_examples_t) on db://test" in result.output
    assert result.output.count("state=claim_complete") == 2  # streamed once + detail
    assert "[state: running]" in result.output
    assert "[state: finished]" in result.output
    assert slept == [0.5, 0.5]  # interval floor
    assert "job_id:   j" in result.output


def test_tail_once_and_ctrl_c(monkeypatch: pytest.MonkeyPatch) -> None:
    job = FakeJob("j", state="running")
    fake = FakeConn(jobs=[job])
    patch_backend(monkeypatch, _common, fake)
    monkeypatch.setattr(time, "sleep", lambda _s: pytest.fail("must not sleep"))
    result = runner.invoke(jobs.app, ["tail", "j", "--once"])
    assert result.exit_code == 0, result.output
    assert "[state: running]" in result.output

    def _interrupt(_s: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", _interrupt)
    result = runner.invoke(jobs.app, ["tail", "j"])
    assert result.exit_code == 0, result.output
    assert "job_id:" not in result.output  # no final detail after Ctrl-C

    result = runner.invoke(jobs.app, ["tail", "ghost"])
    assert result.exit_code == 1


def test_table_for_tolerates_listing_failure() -> None:
    class _Broken:
        def list_jobs(self):
            raise RuntimeError("down")

    assert jobs._table_for(_Broken(), "j") is None
    assert jobs._table_for(FakeConn(jobs=[FakeJob("j")]), "j") is None  # "-" → None

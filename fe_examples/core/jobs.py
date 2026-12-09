"""Shared read/format helpers for server-side jobs.

Two surfaces expose a job: ``db.list_jobs()`` returns lightweight ``JobInfo``
rows whose fields are properties (``job_id, table, job_type, state,
created_at_millis``), and ``db.open_job(id)`` returns a ``Job`` handle whose
fields are methods since lancedb 0.43 (``id(), job_id(), state(), job_type(),
creation_ms(), spec(), result(), failure(), events()``). The ``jobs`` CLI, the
refresh helper, and the TUI all read them through the accessors here so every
view shows the same fields the same way.

Every accessor goes through :func:`job_field` with a fallback on purpose: a
field that disappears should degrade to ``-`` rather than raise mid-render.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = ["running"]
ALL_STATUSES = ["running", "finished", "failed", "cancelled"]
TERMINAL_STATUSES = frozenset({"finished", "failed", "cancelled"})

# The client normalizes most states, but raw registry states can pass through
# (Created, Queued, Claim, Heartbeat, ClaimComplete, Succeeded, TimedOut…).
_STATUS_ALIASES: dict[str, str] = {
    "running": "running",
    "created": "running",
    "queued": "running",
    "pending": "running",
    "in_progress": "running",
    "inprogress": "running",
    "claim": "running",
    "heartbeat": "running",
    "claim_complete": "running",
    "claimcomplete": "running",
    "finished": "finished",
    "done": "finished",
    "succeeded": "finished",
    "success": "finished",
    "completed": "finished",
    "failed": "failed",
    "error": "failed",
    "timed_out": "failed",
    "timedout": "failed",
    "cancelled": "cancelled",
    "canceled": "cancelled",
}

# Event columns worth showing first when rendering job.events() rows.
_EVENT_PREFERRED = (
    "state",
    "rows_processed",
    "emitted_by",
    "emitted_from",
    "claim_entity",
    "updated_by",
)


def normalize_status(raw: object) -> str:
    """Map any state spelling to ``running|finished|failed|cancelled`` (or ``unknown``)."""
    if raw is None:
        return "unknown"
    text = (
        str(getattr(raw, "value", raw))
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )
    if not text:
        return "unknown"
    return _STATUS_ALIASES.get(text, text)


def job_field(obj: object, name: str) -> Any:
    """``obj.<name>`` from a ``JobInfo`` property or a ``Job`` method, else ``None``.

    lancedb 0.43 made ``Job`` data method-only (``job.state()``, ``job.result()``,
    ``job.id()``…; no property aliases remain), while ``JobInfo`` rows keep
    properties. A bare ``getattr`` on a ``Job`` now returns the bound method, so
    every read goes through here. A method that raises reads as ``None``.
    """
    value = getattr(obj, name, None)
    if callable(value):
        try:
            return value()
        except Exception as exc:  # noqa: BLE001 - a missing field degrades, never raises
            logger.debug("%s() failed: %s", name, exc)
            return None
    return value


def job_status(obj: object) -> str:
    """Normalized status from a ``JobInfo`` (``state``) or a ``Job`` (``state()`` / ``status()``)."""
    state = job_field(obj, "state")
    if state is None:
        status = getattr(obj, "status", None)
        if callable(status):
            try:
                state = status()
            except Exception as exc:  # noqa: BLE001
                logger.debug("status() failed: %s", exc)
                state = None
    return normalize_status(state)


def is_terminal(obj: object) -> bool:
    return job_status(obj) in TERMINAL_STATUSES


def refresh_status(job: object) -> str:
    """Re-read a ``Job`` from the server, then return its normalized status.

    ``Job.state()`` is the *last observed* state: it never changes on its own, so
    a poll loop that reads it without ``refresh()`` sees the same value forever.
    A job with no ``refresh`` (or one that fails) falls back to ``job_status``.
    """
    refresh = getattr(job, "refresh", None)
    if callable(refresh):
        try:
            refresh()
        except Exception as exc:  # noqa: BLE001 - fall back to the cached state
            logger.debug("refresh() failed: %s", exc)
    return job_status(job)


def job_id(obj: object) -> str:
    """``JobInfo.job_id``, or a ``Job``'s selected attempt (``job_id()``, else ``id()``)."""
    return str(job_field(obj, "job_id") or job_field(obj, "id") or "-")


def job_type(obj: object) -> str:
    return str(job_field(obj, "job_type") or "-")


def job_table(obj: object, table: str | None = None) -> str:
    """The table a job targets: ``JobInfo.table``; a ``Job`` has none, so callers pass it."""
    return str(job_field(obj, "table") or table or "-")


def job_spec(obj: object) -> dict[str, Any]:
    """The job spec as a dict (``Job.spec()`` may already be decoded, or JSON text)."""
    spec = job_field(obj, "spec")
    if spec is None:
        spec = job_field(obj, "spec_json")
    if isinstance(spec, (bytes, str)):
        try:
            spec = json.loads(spec)
        except (ValueError, TypeError):
            return {}
    return spec if isinstance(spec, dict) else {}


def job_column(obj: object) -> str | None:
    spec = job_spec(obj)
    column = spec.get("column")
    if column is None and isinstance(spec.get("columns"), list) and spec["columns"]:
        column = spec["columns"][0]
    return str(column) if column is not None else None


def job_target(obj: object, table: str | None = None) -> str:
    """``table.column`` when both are known, else whichever is."""
    t = job_table(obj, table)
    c = job_column(obj)
    if c and t != "-":
        return f"{t}.{c}"
    return c or t


def created_ms(obj: object) -> int | None:
    for attr in ("created_at_millis", "creation_ms"):
        value = job_field(obj, attr)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return None


def format_ms(ms: int | None) -> str:
    """A UTC ``YYYY-MM-DD HH:MM:SS`` stamp, or ``-``."""
    if ms is None:
        return "-"
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def age(obj: object, now_ms: int | None = None) -> str:
    """``12s`` / ``3m`` / ``2h`` / ``5d`` since the job was created, or ``-``."""
    start = created_ms(obj)
    if start is None:
        return "-"
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    secs = max(0, (now - start) // 1000)
    if secs < 60:
        return f"{secs}s"
    if secs < 3600:
        return f"{secs // 60}m"
    if secs < 86400:
        return f"{secs // 3600}h"
    return f"{secs // 86400}d"


def format_payload(value: object) -> str:
    """Pretty-print a spec/result payload (dict, pydantic model, or JSON text)."""
    if value is None or value == {} or value == "":
        return ""
    if hasattr(value, "model_dump"):
        try:
            value = value.model_dump()
        except Exception:  # noqa: BLE001
            value = str(value)
    if isinstance(value, (bytes, str)):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return str(value)
    try:
        return json.dumps(value, indent=2, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def format_failure(failure: object) -> str:
    """``phase=execute retryable=True — worker died`` from a ``JobFailureInfo``."""
    if failure is None:
        return ""
    if isinstance(failure, str):
        return failure
    phase = getattr(failure, "phase", None)
    retryable = getattr(failure, "retryable", None)
    message = getattr(failure, "message", None) or str(failure)
    bits = []
    if phase:
        bits.append(f"phase={phase}")
    if retryable is not None:
        bits.append(f"retryable={retryable}")
    return (" ".join(bits) + " — " if bits else "") + str(message)


def fetch_events(
    job: object, limit: int | None = 1000, filter: str | None = None
) -> Any | None:
    """``job.events(...)`` as a ``pa.Table``, or ``None`` when unsupported/unavailable.

    The server silently truncates at 1000 rows, so a limit is always passed.
    """
    events = getattr(job, "events", None)
    if not callable(events):
        return None
    try:
        kwargs: dict[str, Any] = {"limit": limit}
        if filter:
            kwargs["filter"] = filter
        return events(**kwargs)
    except Exception as exc:  # noqa: BLE001 - events are optional detail
        logger.debug("events() unavailable: %s", exc)
        return None


def event_rows(events: Any) -> list[dict[str, Any]]:
    if events is None:
        return []
    if isinstance(events, list):
        return [dict(r) for r in events]
    to_pylist = getattr(events, "to_pylist", None)
    if callable(to_pylist):
        return [dict(r) for r in to_pylist()]
    return []


def format_event(row: dict[str, Any]) -> str:
    """One event as ``k=v`` pairs, preferred columns first, empty values dropped."""
    ordered = [k for k in _EVENT_PREFERRED if k in row] + sorted(
        k for k in row if k not in _EVENT_PREFERRED
    )
    parts = []
    for key in ordered:
        value = row[key]
        if value is None or value == "" or value == {}:
            continue
        if isinstance(value, (dict, list)):
            value = json.dumps(value, default=str)
        parts.append(f"{key}={value}")
    return " ".join(parts)


def format_events(events: Any, limit: int | None = 10) -> list[str]:
    rows = event_rows(events)
    shown = rows if limit is None else rows[-limit:]
    return [format_event(r) for r in shown]


def rows_processed(events: Any) -> tuple[int, int]:
    """``(claims completed, rows processed)`` summed over ``claim_complete`` events."""
    claims = 0
    rows = 0
    for r in event_rows(events):
        if (
            normalize_status(r.get("state")) == "running"
            and str(r.get("state", "")).lower().replace("_", "") == "claimcomplete"
        ):
            claims += 1
            value = r.get("rows_processed")
            if isinstance(value, (int, float)):
                rows += int(value)
    return claims, rows


def progress_summary(job: object, events: Any = None) -> str:
    """A one-line progress read: the terminal result if present, else event counts."""
    result = job_field(job, "result")
    if result is not None:
        payload = result.model_dump() if hasattr(result, "model_dump") else result
        if isinstance(payload, dict):
            keys = [
                k
                for k in (
                    "rows_assigned",
                    "rows_filled",
                    "rows_failed",
                    "rows_remaining",
                )
                if k in payload
            ]
            if keys:
                return " · ".join(f"{k} {payload[k]}" for k in keys)
    claims, rows = rows_processed(events)
    if claims:
        return f"claims {claims} complete · {rows:,} rows processed"
    return ""


def status_counts(jobs: list) -> str:
    """``2 running · 1 failed`` — a one-line tally for a list of jobs."""
    counts: dict[str, int] = {}
    for j in jobs:
        key = job_status(j)
        counts[key] = counts.get(key, 0) + 1
    order = {s: i for i, s in enumerate(ALL_STATUSES)}
    ranked = sorted(counts.items(), key=lambda kv: order.get(kv[0], len(order)))
    return " · ".join(f"{n} {status}" for status, n in ranked)


def sort_newest_first(jobs: list) -> list:
    """Sort by creation time, newest first (undated ones last)."""
    return sorted(
        jobs,
        key=lambda j: (created_ms(j) is None, -(created_ms(j) or 0)),
    )


def filter_jobs(
    jobs: list,
    *,
    table: str | None = None,
    job_type_: str | None = None,
    statuses: list[str] | set[str] | None = None,
) -> list:
    wanted = {normalize_status(s) for s in statuses} if statuses else None
    out = []
    for j in jobs:
        if table and job_table(j) != table:
            continue
        if job_type_ and job_type(j) != job_type_:
            continue
        if wanted is not None and job_status(j) not in wanted:
            continue
        out.append(j)
    return out


def format_job_label(info: object) -> str:
    """Compact TUI leaf: ``running   function_refresh  3m  fe_examples_images``."""
    return (
        f"{job_status(info):<9} {job_type(info):<17} {age(info):>4}  {job_table(info)}"
    )


def format_job_row(info: object) -> str:
    """CLI row: status, type, age, created (UTC), table, job id."""
    return (
        f"{job_status(info):<9} {job_type(info):<17} {age(info):>5}  "
        f"{format_ms(created_ms(info))}  {job_table(info):<32} {job_id(info)}"
    )


def format_detail(
    job: object,
    events: Any = None,
    events_limit: int | None = 10,
    *,
    table: str | None = None,
) -> str:
    """Render a ``Job`` (or ``JobInfo``) as text: identity, spec, result, failure, events."""
    lines = [
        f"job_id:   {job_id(job)}",
        f"state:    {job_status(job)}",
        f"type:     {job_type(job)}",
        f"table:    {job_table(job, table)}",
        f"target:   {job_target(job, table)}",
        f"created:  {format_ms(created_ms(job))} ({age(job)} ago)",
    ]
    spec = format_payload(job_spec(job))
    if spec:
        lines.append("spec:")
        lines += [f"    {line}" for line in spec.splitlines()]
    result = format_payload(job_field(job, "result"))
    if result:
        lines.append("result:")
        lines += [f"    {line}" for line in result.splitlines()]
    failure = format_failure(job_field(job, "failure"))
    if failure:
        lines.append(f"failure:  {failure}")
    if events is not None:
        rows = event_rows(events)
        shown = format_events(events, events_limit)
        label = f"events ({len(rows)} fetched"
        if events_limit is not None and len(rows) > len(shown):
            label += f", showing last {len(shown)}"
        label += "; server caps at 1000 unless --limit):"
        lines.append(label)
        lines += [f"    {line}" for line in shown] or ["    (none)"]
    return "\n".join(lines)


def sample_progress(job: Any, progress_log: list[dict[str, Any]] | None) -> None:
    """Append ``job.progress()`` to ``progress_log``, stamped with the client's clock.

    The snapshot carries the scheduler's view (``phase``, ``active_workers``,
    ``rows_computed``, ``worker_fleet``), which the job result only summarizes
    once the job ends. A job without ``progress`` (or a failed read) adds
    nothing: the log is diagnostic detail, never a reason to stop waiting.
    """
    if progress_log is None:
        return
    progress = getattr(job, "progress", None)
    if not callable(progress):
        return
    try:
        snapshot = progress()
    except Exception as exc:  # noqa: BLE001 - progress is optional detail
        logger.debug("progress() failed: %s", exc)
        return
    if isinstance(snapshot, dict):
        progress_log.append({"client_ms": int(time.time() * 1000), **snapshot})


def wait_for_job(
    job: Any,
    *,
    timeout: timedelta,
    poll_s: float = 5.0,
    on_progress: Callable[[str, str], None] | None = None,
    label: str = "job",
    progress_log: list[dict[str, Any]] | None = None,
) -> Any:
    """Block until ``job`` is terminal, logging progress, then return ``job.wait()``.

    ``job.wait`` alone is silent for the whole run; refreshing the record and
    the ``claim_complete`` events every ``poll_s`` gives a heartbeat in the logs.
    Raises ``JobFailedError`` / ``JobCancelledError`` / ``TimeoutError`` from
    ``wait`` itself so callers see the SDK's own error types. ``progress_log``
    collects one :func:`sample_progress` snapshot per poll, and a last one at
    the end.
    """
    deadline = time.monotonic() + timeout.total_seconds()
    last_line = None
    while True:
        status = refresh_status(job)
        sample_progress(job, progress_log)
        if status in TERMINAL_STATUSES:
            break
        summary = progress_summary(
            job, fetch_events(job, limit=1000, filter="state = 'claim_complete'")
        )
        line = f"{label} {job_id(job)} {status}" + (f" · {summary}" if summary else "")
        if line != last_line:
            logger.info(line)
            if on_progress:
                on_progress(status, summary)
            last_line = line
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{label} {job_id(job)} still {status} after {timeout}")
        time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))
    remaining = max(1.0, deadline - time.monotonic())
    return job.wait(timeout=timedelta(seconds=remaining))


# --- refresh-job diagnostics ------------------------------------------------
#
# A finished ``function_refresh`` job reports its own timeline in
# ``result["summary"]`` (``*_at_millis`` marks, worker and split counts, a
# batch-latency histogram), and its events carry one record per split. The
# helpers below turn those into plain rows for a run report. Every one of them
# tolerates a missing field: older servers omit some marks.

# (mark, phase that ends at it), in order. A phase starts at the previous mark
# that is present, or at the job's creation. ``queued_at_millis`` and
# ``execution_started_at_millis`` come from the job's lifecycle events (see
# :func:`lifecycle_marks`); the rest from the result summary.
SCHEDULING_MARKS: tuple[tuple[str, str], ...] = (
    ("queued_at_millis", "admission"),
    ("execution_started_at_millis", "queue wait"),
    ("supervisor_started_at_millis", "supervisor start"),
    ("planned_at_millis", "planning"),
    ("first_worker_launched_at_millis", "worker launch"),
    ("first_worker_ready_at_millis", "worker cold start"),
    ("first_split_started_at_millis", "dispatch"),
    ("last_split_finished_at_millis", "execution"),
    ("publications_done_at_millis", "publish"),
    ("finished_at_millis", "finalize"),
)


def result_summary(result: Any) -> dict[str, Any]:
    """``result["summary"]`` of a refresh job as a dict (empty when absent)."""
    payload = result.model_dump() if hasattr(result, "model_dump") else result
    if isinstance(payload, (bytes, str)):
        try:
            payload = json.loads(payload)
        except (ValueError, TypeError):
            return {}
    summary = payload.get("summary") if isinstance(payload, dict) else None
    return dict(summary) if isinstance(summary, dict) else {}


def _payload(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("payload")
    if isinstance(value, dict):
        return value
    if isinstance(value, (bytes, str)) and value:
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def _ms(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def lifecycle_marks(events: Any) -> dict[str, int]:
    """When the job was admitted to the queue and when execution started, from its events."""
    marks: dict[str, int] = {}
    for row in event_rows(events):
        at = _ms(row.get("updated_at_millis"))
        if at is None:
            continue
        state = str(row.get("state") or "").lower()
        if state == "queued":
            marks.setdefault("queued_at_millis", at)
        elif _payload(row).get("phase") == "execution_started":
            marks.setdefault("execution_started_at_millis", at)
    return marks


def scheduling_breakdown(
    summary: dict[str, Any],
    creation_ms: int | None,
    marks: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """The job's phases in order: ``{phase, start_ms, end_ms, seconds}``.

    Missing marks are skipped, so their time folds into the next phase. A mark
    earlier than the one before it (clock skew between services) counts as zero.
    """
    stamps = {
        **{k: v for k, v in summary.items() if _ms(v) is not None},
        **(marks or {}),
    }
    start = _ms(creation_ms)
    phases: list[dict[str, Any]] = []
    for key, label in SCHEDULING_MARKS:
        end = _ms(stamps.get(key))
        if end is None:
            continue
        if start is None:
            start = end
            continue
        end = max(end, start)
        phases.append(
            {
                "phase": label,
                "start_ms": start,
                "end_ms": end,
                "seconds": (end - start) / 1000,
            }
        )
        start = end
    return phases


def split_records(events: Any) -> list[dict[str, Any]]:
    """One row per executed split, from the ``claim_complete`` events, oldest first.

    Each split names its worker, its row range and timing (``slot_wait_ms`` is
    time queued on the worker before an executor took it), and carries the
    utilization of the claim that completed it.
    """
    out: list[dict[str, Any]] = []
    for row in event_rows(events):
        if str(row.get("state") or "").lower() != "claim_complete":
            continue
        payload = _payload(row)
        completion = payload.get("function_worker_completion") or {}
        utilization = completion.get("utilization") or {}
        for rec in payload.get("function_refresh_split_records") or ():
            latency = rec.get("batch_latency") or {}
            out.append(
                {
                    "split_id": rec.get("split_id"),
                    "worker_id": rec.get("worker_id") or completion.get("worker_id"),
                    "fragment_id": rec.get("fragment_id"),
                    "rows": rec.get("rows_assigned"),
                    "batches": rec.get("batches"),
                    "attempts": rec.get("attempts"),
                    "started_ms": _ms(rec.get("started_at_millis")),
                    "finished_ms": _ms(rec.get("finished_at_millis")),
                    "execution_ms": rec.get("execution_millis"),
                    "slot_wait_ms": rec.get("slot_wait_millis"),
                    "upload_ms": rec.get("upload_millis"),
                    "finalize_ms": rec.get("finalize_millis"),
                    "batch_latency_max_ms": (latency.get("max_micros") or 0) / 1000,
                    "cpu_utilization": utilization.get("cpu_utilization"),
                    "peak_memory_bytes": utilization.get("peak_memory_bytes"),
                    "memory_limit_bytes": utilization.get("memory_limit_bytes"),
                    "resource_class": completion.get("resource_class"),
                }
            )
    return sorted(out, key=lambda r: (r["started_ms"] is None, r["started_ms"] or 0))


def executor_processes(events: Any) -> int | None:
    """The most executor processes any worker reported when it claimed a split."""
    seen = [
        n
        for row in event_rows(events)
        if str(row.get("state") or "").lower() == "claim"
        and (n := _ms(_payload(row).get("executor_processes"))) is not None
    ]
    return max(seen) if seen else None


def resource_decisions(events: Any) -> list[dict[str, Any]]:
    """The scheduler's worker-count decisions: ``{at_ms, action, worker_count, reason}``."""
    out = []
    for row in event_rows(events):
        decision = _payload(row).get("function_refresh_resource_decision")
        if not isinstance(decision, dict):
            continue
        out.append(
            {
                "at_ms": _ms(row.get("updated_at_millis")),
                "action": decision.get("action"),
                "worker_count": decision.get("worker_count"),
                "reason": decision.get("reason"),
            }
        )
    return sorted(out, key=lambda r: r["at_ms"] or 0)

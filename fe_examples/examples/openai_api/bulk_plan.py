"""Sizing a bulk embedding refresh to the cluster, and shaping its diagnostics.

Client-side only: nothing here runs on a worker or imports ``openai``. The
step (:mod:`~fe_examples.examples.openai_api.bulk`) calls these around the
refresh; the report (:mod:`~fe_examples.examples.openai_api.bulk_report`)
reads what they produce. Everything but :func:`cluster_profile` is pure.

How the cluster shapes a refresh (demos, 2026-11-10): a 200-row Function
refresh launched 5 workers with 4 executor processes each, cut the table into
20 splits of 10 rows and called the Function 40 times, 5 rows a call. Every
executor process is an *instance* of the Function with its own rate limiter,
so the plan pins one process per worker (the work waits on OpenAI, so the
Function's threads give the concurrency) and shares the account's limit
between the workers it expects.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fe_examples.core import jobs as jobs_mod
from fe_examples.examples.openai_api.bulk_embedding import (
    BATCH_FIELDS,
    DEFAULT_RPM,
    DEFAULT_TPM,
    HEADROOM,
    MAX_INPUT_TOKENS,
    MAX_INPUTS,
    MAX_REQUEST_TOKENS,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
# Where run files and their PDFs go (gitignored), relative to the working dir.
REPORT_DIR_DEFAULT = "reports/openai_bulk"
# Workers the demos cluster launched for every multi-row refresh seen so far.
DEFAULT_WORKERS = 5
# Executor processes per worker this step asks for (the server default is 4).
PROCESSES_PER_WORKER = 1
# Job creation to first split started, typical on demos (2026-11-10: 6.0-6.4 s).
SCHEDULING_OVERHEAD_S = 6.0
# Rows per Function call never go below this, so small tables still batch.
MIN_BATCH_ROWS = 256
TOKEN_BINS = 20
PREVIEW_CHARS = 200


# --- the cluster --------------------------------------------------------------


@dataclass
class ClusterProfile:
    """What the cluster looked like before the run, and how many workers to plan for."""

    workers: int
    source: str  # "--instances", "recent jobs" or "default"
    jobs_seen: int = 0
    recent: list[dict[str, Any]] = field(default_factory=list)
    gpu_classes: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _gpu_classes(conn: Any) -> list[dict[str, Any]]:
    listing = getattr(conn, "list_gpu_classes", None)
    if not callable(listing):
        return []
    try:
        classes = list(listing())
    except Exception as exc:  # noqa: BLE001 - optional context for the report
        logger.debug("list_gpu_classes failed: %s", exc)
        return []
    keys = (
        "name",
        "cpu_millis",
        "memory_bytes",
        "gpu_model",
        "max_gpu_count_per_worker",
    )
    return [{k: getattr(c, k, None) for k in keys} for c in classes]


def cluster_profile(
    conn: Any, *, instances: int = 0, scan: int = 500, open_limit: int = 5
) -> ClusterProfile:
    """Plan for ``instances`` workers if given, else the most recent refreshes' high mark.

    Reads at most ``scan`` job rows and opens at most ``open_limit`` finished
    ``function_refresh`` jobs, newest first (each open is a round trip: opening
    20 took 25 s on demos). A bulk run's own job is among
    them next time, so the plan follows the cluster as it is actually sized.
    """
    gpu = _gpu_classes(conn)
    if instances > 0:
        return ClusterProfile(
            workers=int(instances), source="--instances", gpu_classes=gpu
        )
    recent: list[dict[str, Any]] = []
    try:
        infos = list(itertools.islice(iter(conn.list_jobs()), scan))
    except Exception as exc:  # noqa: BLE001 - fall back to the default
        logger.warning(
            "could not list jobs (%s); planning for %d workers", exc, DEFAULT_WORKERS
        )
        infos = []
    refreshes = [
        i
        for i in infos
        if jobs_mod.job_type(i) == "function_refresh"
        and jobs_mod.job_status(i) == "finished"
    ]
    for info in jobs_mod.sort_newest_first(refreshes)[:open_limit]:
        try:
            summary = jobs_mod.result_summary(
                jobs_mod.job_field(conn.open_job(jobs_mod.job_id(info)), "result")
            )
        except Exception as exc:  # noqa: BLE001 - one unreadable job is not fatal
            logger.debug("open_job(%s) failed: %s", jobs_mod.job_id(info), exc)
            continue
        if summary.get("workers_launched"):
            recent.append(
                {
                    "job_id": jobs_mod.job_id(info),
                    "table": jobs_mod.job_table(info),
                    "rows": summary.get("rows_assigned"),
                    "workers_launched": int(summary["workers_launched"]),
                    "splits": summary.get("splits"),
                    "batches": summary.get("batches"),
                }
            )
    if recent:
        workers = max(r["workers_launched"] for r in recent)
        return ClusterProfile(
            workers=workers,
            source="recent jobs",
            jobs_seen=len(recent),
            recent=recent,
            gpu_classes=gpu,
        )
    return ClusterProfile(workers=DEFAULT_WORKERS, source="default", gpu_classes=gpu)


# --- the plan -----------------------------------------------------------------


@dataclass(frozen=True)
class RefreshPlan:
    """How one refresh is sized: rows per call, per-instance rate shares, a duration guess."""

    rows: int
    est_tokens: int
    instances: int
    processes_per_worker: int
    batch_size: int
    account_tpm: int
    account_rpm: int
    limits_source: str
    share_tpm: int
    share_rpm: int
    request_token_cap: int
    est_requests: int
    predicted_s: float

    def refresh_options(self) -> dict[str, int]:
        """Keyword arguments for ``refresh_column_async``."""
        return {
            "batch_size": self.batch_size,
            "max_executor_processes_per_worker": self.processes_per_worker,
        }

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "refresh_options": self.refresh_options()}


def plan_refresh(
    *,
    rows: int,
    est_tokens: int,
    workers: int,
    tpm: int = 0,
    rpm: int = 0,
    processes_per_worker: int = PROCESSES_PER_WORKER,
) -> RefreshPlan:
    """Size a refresh of ``rows`` rows (about ``est_tokens`` tokens) for ``workers`` workers.

    * ``batch_size`` gives every instance at least two calls, so a slow call
      does not leave the others idle at the end, and never exceeds one
      request's input cap, so a call is one full request or several;
    * each instance gets ``HEADROOM / instances`` of the account's tokens and
      requests per minute (the Function learns the real limits from OpenAI's
      headers; ``tpm`` / ``rpm`` here are only for the duration guess unless
      set explicitly, when they cap the learned ones);
    * the predicted duration is whichever limit binds, plus scheduling.
    """
    rows = max(int(rows), 0)
    instances = max(int(workers), 1) * max(int(processes_per_worker), 1)
    batch_size = min(MAX_INPUTS, max(MIN_BATCH_ROWS, math.ceil(rows / (2 * instances))))
    account_tpm = int(tpm) or DEFAULT_TPM
    account_rpm = int(rpm) or DEFAULT_RPM
    source = (
        "--tpm/--rpm" if (tpm or rpm) else "assumed (tier 1) until OpenAI's headers"
    )
    share_tpm = max(int(account_tpm * HEADROOM / instances), MAX_INPUT_TOKENS)
    share_rpm = max(int(account_rpm * HEADROOM / instances), 1)
    request_cap = min(MAX_REQUEST_TOKENS, share_tpm)
    est_requests = max(
        math.ceil(est_tokens / request_cap) if est_tokens else 0,
        math.ceil(rows / MAX_INPUTS),
    )
    token_minutes = est_tokens / (account_tpm * HEADROOM) if est_tokens else 0.0
    request_minutes = est_requests / (account_rpm * HEADROOM) if est_requests else 0.0
    predicted = max(token_minutes, request_minutes) * 60 + SCHEDULING_OVERHEAD_S
    return RefreshPlan(
        rows=rows,
        est_tokens=int(est_tokens),
        instances=instances,
        processes_per_worker=max(int(processes_per_worker), 1),
        batch_size=batch_size,
        account_tpm=account_tpm,
        account_rpm=account_rpm,
        limits_source=source,
        share_tpm=share_tpm,
        share_rpm=share_rpm,
        request_token_cap=request_cap,
        est_requests=est_requests,
        predicted_s=round(predicted, 1),
    )


# --- diagnostics --------------------------------------------------------------

BATCH_COLUMNS: tuple[str, ...] = tuple(name for name, _ in BATCH_FIELDS)
_TEXT_BATCH_COLUMNS = frozenset(name for name, kind in BATCH_FIELDS if kind == "string")


def as_int(value: Any, default: int = 0) -> int:
    """``value`` as an int, or ``default`` for NULL and anything not a finite number.

    The read-back runs after a paid refresh, so an odd value in one row must
    not cost the run file.
    """
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return int(value)
    return default


def instance_of(batch_id: str) -> str:
    """``host/pid`` of a ``host/pid/seq`` batch id: the Function instance that ran it."""
    return str(batch_id).rsplit("/", 1)[0]


def batch_records(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per ``batch_id``, from rows that repeat their batch's diagnostics.

    Adds the batch's own row statuses and its summed ``token_count``, which
    includes the part of truncated rows that was not sent.
    """
    batches: dict[str, dict[str, Any]] = {}
    for row in rows:
        batch_id = row.get("batch_id")
        if not batch_id:
            continue  # a row the refresh has not filled
        record: dict[str, Any] | None = batches.get(batch_id)
        if record is None:
            record = {
                c: row.get(c)
                if c in _TEXT_BATCH_COLUMNS
                else as_int(row.get(c), -1 if c == "rl_min_remaining_tokens" else 0)
                for c in BATCH_COLUMNS
            }
            record["instance"] = instance_of(batch_id)
            record["row_tokens"] = 0
            record["statuses"] = Counter()
            batches[batch_id] = record
        record["row_tokens"] += as_int(row.get("token_count"))
        record["statuses"][str(row.get("embed_status"))] += 1
    out = []
    for record in batches.values():
        record["statuses"] = dict(record["statuses"])
        out.append(record)
    return sorted(out, key=lambda r: (r.get("batch_started_ms") or 0, r["batch_id"]))


def percentile(values: Sequence[float], q: float) -> float | None:
    """The ``q`` quantile (0-1) by linear interpolation, or ``None`` for no values."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * min(max(q, 0.0), 1.0)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def histogram(values: Sequence[float], bins: int = TOKEN_BINS) -> dict[str, list]:
    """Equal-width bins over ``values``: ``{"edges": [...], "counts": [...]}``."""
    if not values:
        return {"edges": [], "counts": []}
    low, high = float(min(values)), float(max(values))
    if high == low:
        return {"edges": [low, high + 1], "counts": [len(values)]}
    width = (high - low) / bins
    counts = [0] * bins
    for v in values:
        counts[min(int((float(v) - low) / width), bins - 1)] += 1
    return {"edges": [low + i * width for i in range(bins + 1)], "counts": counts}


def token_stats(counts: Sequence[int]) -> dict[str, Any]:
    """Totals, spread and a histogram of per-row token counts (rows with tokens only)."""
    present = [int(c) for c in counts if c]
    return {
        "rows": len(present),
        "total": sum(present),
        "mean": sum(present) / len(present) if present else None,
        "min": min(present, default=None),
        "p50": percentile(present, 0.5),
        "p95": percentile(present, 0.95),
        "max": max(present, default=None),
        "over_input_limit": sum(c > MAX_INPUT_TOKENS for c in present),
        "histogram": histogram(present),
    }


def norm_stats(vectors: Iterable[Sequence[float] | None]) -> dict[str, Any]:
    """L2 norms of sampled vectors: OpenAI's are unit length, zeros mark empty rows."""
    norms = [
        math.sqrt(sum(float(x) * float(x) for x in v))
        for v in vectors
        if isinstance(v, (list, tuple)) and all(isinstance(x, (int, float)) for x in v)
    ]
    nonzero = [n for n in norms if n > 0]
    return {
        "sampled": len(norms),
        "zero": len(norms) - len(nonzero),
        "min": min(nonzero, default=None),
        "max": max(nonzero, default=None),
        "mean": sum(nonzero) / len(nonzero) if nonzero else None,
    }


def job_diagnostics(
    job: Any, events: Any, progress_log: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Everything the report needs about one refresh job, from its record and events."""
    result = jobs_mod.job_field(job, "result")
    payload = result.model_dump() if hasattr(result, "model_dump") else result
    summary = jobs_mod.result_summary(result)
    creation = jobs_mod.created_ms(job)
    marks = jobs_mod.lifecycle_marks(events)
    return {
        "job_id": jobs_mod.job_id(job),
        "state": jobs_mod.job_status(job),
        "creation_ms": creation,
        "result": payload if isinstance(payload, dict) else None,
        "summary": summary,
        "lifecycle": marks,
        "scheduling": jobs_mod.scheduling_breakdown(summary, creation, marks),
        "splits": jobs_mod.split_records(events),
        "executor_processes": jobs_mod.executor_processes(events),
        "resource_decisions": jobs_mod.resource_decisions(events),
        "events_fetched": len(jobs_mod.event_rows(events)),
        "progress": list(progress_log or []),
    }


# A job created this long before the bind still counts as one of its refreshes
# (client and server clocks differ).
CLOCK_SLACK_MS = 5_000


def _rows_assigned(job: Any) -> int:
    result = jobs_mod.job_field(job, "result")
    payload = result.model_dump() if hasattr(result, "model_dump") else result
    if isinstance(payload, dict):
        return as_int(payload.get("rows_assigned"))
    return as_int(getattr(result, "rows_assigned", None))


def refresh_jobs(
    conn: Any, table: str, *, since_ms: int, ours: str | None, scan: int = 300
) -> tuple[Any | None, list[dict[str, Any]]]:
    """The refresh job that did the work on ``table`` since ``since_ms``, and all of them.

    Declaring a Function column with automatic refresh on makes the server
    start its own refresh, racing the one the step submits; whichever runs
    first computes every row and the other finds nothing to do. So the job
    worth reporting is the one that assigned the most rows (``ours`` on a tie,
    or when no other is found). Returns ``(job, [summary per job])``.
    """
    try:
        infos = list(itertools.islice(iter(conn.list_jobs()), scan))
    except Exception as exc:  # noqa: BLE001 - fall back to our own job
        logger.warning("could not list jobs (%s); reporting the step's own job", exc)
        infos = []
    ids = [
        jobs_mod.job_id(i)
        for i in infos
        if jobs_mod.job_type(i) == "function_refresh"
        and jobs_mod.job_table(i) == table
        and (jobs_mod.created_ms(i) or 0) >= since_ms - CLOCK_SLACK_MS
    ]
    if ours and ours not in ids:
        ids.append(ours)
    opened: list[tuple[Any, dict[str, Any]]] = []
    for job_id in ids:
        try:
            job = conn.open_job(job_id)
        except Exception as exc:  # noqa: BLE001 - one unreadable job is not fatal
            logger.debug("open_job(%s) failed: %s", job_id, exc)
            continue
        summary = jobs_mod.result_summary(jobs_mod.job_field(job, "result"))
        opened.append(
            (
                job,
                {
                    "job_id": job_id,
                    "ours": job_id == ours,
                    "automatic": "automatic" in jobs_mod.job_spec(job),
                    "created_ms": jobs_mod.created_ms(job),
                    "state": jobs_mod.job_status(job),
                    "rows_assigned": _rows_assigned(job),
                    "workers_launched": summary.get("workers_launched"),
                    "splits": summary.get("splits"),
                    "batches": summary.get("batches"),
                },
            )
        )
    if not opened:
        return None, []
    job, _ = max(opened, key=lambda pair: (pair[1]["rows_assigned"], pair[1]["ours"]))
    related = sorted((r for _, r in opened), key=lambda r: r["created_ms"] or 0)
    return job, related


def rate_limit_summary(batches: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What the instances learned from OpenAI's headers and how hard they leaned on it."""
    limits = [n for b in batches if (n := as_int(b.get("rl_limit_tpm"))) > 0]
    remaining = [
        n for b in batches if (n := as_int(b.get("rl_min_remaining_tokens"), -1)) >= 0
    ]
    return {
        "learned_tpm": max(limits, default=None),
        "min_remaining_tokens": min(remaining, default=None),
        "retries": sum(as_int(b.get("batch_retries")) for b in batches),
        "wait_ms": sum(as_int(b.get("batch_wait_ms")) for b in batches),
        "requests": sum(as_int(b.get("batch_requests")) for b in batches),
    }


def preview(text: Any, limit: int = PREVIEW_CHARS) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


# --- files ----------------------------------------------------------------------


def _default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_default, sort_keys=False))
    return path


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return data


def ingest_path(report_dir: Path, table: str) -> Path:
    return Path(report_dir) / f"{table}.ingest.json"


def latest_run(report_dir: Path) -> Path | None:
    """The newest run file in ``report_dir`` (ingest sidecars excluded)."""
    runs = [
        p
        for p in Path(report_dir).glob("*.json")
        if not p.name.endswith(".ingest.json")
    ]
    if not runs:
        return None
    return max(runs, key=lambda p: (p.stat().st_mtime, p.name))

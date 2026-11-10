"""Steps: ingest FineWeb-Edu in bulk, embed it with OpenAI, and record the run.

``openai-bulk-ingest`` streams up to 100k FineWeb-Edu documents (10k by
default) into ``openai_bulk_text``, a plain table that is never bound.
``openai-bulk-embed`` replaces ``openai_bulk_embed`` with a fresh copy of it on
every run, so each run binds an empty column and times a full refresh. It
sizes the refresh to the cluster (:mod:`~fe_examples.examples.openai_api.bulk_plan`), binds
:class:`~fe_examples.examples.openai_api.bulk_embedding.openai_bulk_embedding`
and refreshes it. It then writes one JSON file holding the job's scheduling
timeline, every split and every batch, the rate-limit state the instances saw,
and a summary of the table's contents. ``openai-bulk-report`` turns that file
into a one-page PDF without touching the cluster.

The copy is also the cap: a refresh can only send what ingest wrote. The
binding turns automatic refresh off, so the step's own refresh, sized by the
plan, is the only one; a server refresh started at bind time would use default
sizing and race it.
"""

from __future__ import annotations

import logging
import os
import platform
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import Any

import pyarrow as pa

from fe_examples.core import jobs as jobs_mod
from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.package_specs import package_spec
from fe_examples.core.refresh import add_function_column
from fe_examples.core.tables import (
    base_columns,
    bound_function,
    snapshot_table,
    table_exists,
    write_table,
)
from fe_examples.examples.fineweb import sample as fineweb_sample
from fe_examples.examples.fineweb.embed import similarity_demo
from fe_examples.examples.openai_api import bulk_plan
from fe_examples.examples.openai_api.bulk_embedding import (
    BULK_OUTPUT_COLUMNS,
    MAX_INPUT_TOKENS,
    MODEL,
    build_openai_bulk_embedding_udf,
    bulk_embedding_initialization,
)
from fe_examples.examples.openai_api.common import PRICE_PER_M_INPUT, openai_secrets

logger = logging.getLogger(__name__)

MAX_ROWS = 100_000
TABLE = "openai_bulk_text"
REPORT_DIR = bulk_plan.REPORT_DIR_DEFAULT
# FineWeb-Edu's own count (GPT-2 tokenizer), kept for the estimate and as a
# cross-check of the derived `token_count` (cl100k).
SOURCE_TOKENS = "source_token_count"
BULK_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("url", pa.string()),
        ("text", pa.string()),
        ("language", pa.string()),
        (SOURCE_TOKENS, pa.int64()),
    ]
)
EMBED_TABLE = "openai_bulk_embed"
NORM_SAMPLE = 100
READ_PAGE = 10_000  # rows per read-back query
COPY_PAGE = 5_000  # rows per query when copying the source
SAMPLE_ROWS = 3


def _project(batch: pa.RecordBatch) -> pa.RecordBatch:
    """FineWeb's columns → the bulk table's, renaming its ``token_count``."""
    columns = {
        "id": batch.column("id"),
        "url": batch.column("url"),
        "text": batch.column("text"),
        "language": batch.column("language"),
        SOURCE_TOKENS: batch.column("token_count"),
    }
    return pa.RecordBatch.from_pydict(columns, schema=BULK_SCHEMA)


def _stamp() -> str:
    return datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")


def _table_version(table: Any) -> int | None:
    try:
        return int(table.version)
    except Exception:  # noqa: BLE001 - optional detail
        return None


def ingest_run(
    cfg: Config,
    *,
    table_name: str = TABLE,
    rows: int = 10_000,
    hf_dataset: str = "HuggingFaceFW/fineweb-edu",
    hf_subset: str = "sample-10BT",
    min_tokens: int = 200,
    max_tokens: int = 2000,
    batch_size: int = 1000,
    report_dir: str = REPORT_DIR,
    table_write_retries: int = 5,
    table_write_retry_sleep_s: float = 2.0,
) -> None:
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"--rows must be between 1 and {MAX_ROWS:,}, got {rows:,}")
    # Keep the Hugging Face cache in the working dir; set before `datasets` loads.
    os.environ.setdefault("HF_HOME", "./hf_cache")
    conn = connect(cfg)
    target = cfg.table(table_name)
    logger.info(
        "streaming %d rows of %s[%s] (%d-%d tokens) -> %s",
        rows,
        hf_dataset,
        hf_subset,
        min_tokens,
        max_tokens,
        target,
    )
    started = time.perf_counter()
    batches = [
        _project(b)
        # Through the module, so a patched `stream_rows` (the tests) applies here.
        for b in fineweb_sample.sample_batches(
            fineweb_sample.stream_rows(hf_dataset, hf_subset),
            limit=rows,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            batch_size=batch_size,
        )
    ]
    stream_s = time.perf_counter() - started
    if not batches:
        raise RuntimeError(
            f"no rows of {hf_dataset}[{hf_subset}] have {min_tokens}-{max_tokens} tokens"
        )
    started = time.perf_counter()
    table = write_table(
        conn,
        target,
        batches,
        overwrite=True,
        retries=table_write_retries,
        sleep_s=table_write_retry_sleep_s,
    )
    write_s = time.perf_counter() - started
    table.checkout_latest()
    count = int(table.count_rows())
    chars = sum(len(t or "") for b in batches for t in b.column("text").to_pylist())
    source_tokens = sum(
        int(t or 0) for b in batches for t in b.column(SOURCE_TOKENS).to_pylist()
    )
    sidecar = {
        "schema_version": bulk_plan.SCHEMA_VERSION,
        "written_at": datetime.now(tz=UTC).isoformat(),
        "table": target,
        "rows": count,
        "requested_rows": rows,
        "hf_dataset": hf_dataset,
        "hf_subset": hf_subset,
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "batches": len(batches),
        "arrow_bytes": sum(b.nbytes for b in batches),
        "text_chars": chars,
        "source_tokens": source_tokens,
        "stream_s": round(stream_s, 2),
        "write_s": round(write_s, 2),
        "table_version": _table_version(table),
    }
    path = bulk_plan.write_json(
        bulk_plan.ingest_path(Path(report_dir), target), sidecar
    )
    logger.info(
        "%s has %d rows (%d chars, ~%d tokens); streamed in %.1fs, written in %.1fs -> %s",
        target,
        count,
        chars,
        source_tokens,
        stream_s,
        write_s,
        path,
    )
    preview = table.search().select(["id", "text", SOURCE_TOKENS]).limit(3).to_list()
    for row in preview:
        row["text"] = bulk_plan.preview(row.get("text"), 80)
    logger.info("sample:\n%s", format_sample(preview))


def _pending_tokens(table: Any, output_column: str) -> tuple[int, int]:
    """``(rows, source tokens)`` still to embed: one int column read, not the text.

    A table without ``source_token_count`` (not written by openai-bulk-ingest)
    gets a row count and no token estimate.
    """
    names = table.schema.names
    where = f"`{output_column}` IS NULL" if output_column in names else None
    if SOURCE_TOKENS not in names:
        logger.warning("%s has no %s; no token estimate", table.name, SOURCE_TOKENS)
        return int(table.count_rows(where) if where else table.count_rows()), 0
    pending = _read_all(table, [SOURCE_TOKENS], where=where)
    return len(pending), sum(bulk_plan.as_int(r.get(SOURCE_TOKENS)) for r in pending)


def _read_all(
    table: Any, columns: list[str], *, where: str | None = None, page: int = READ_PAGE
) -> list[dict[str, Any]]:
    """Every row's ``columns``, ``page`` rows per query (one query of 100k rows is a lot)."""
    rows: list[dict[str, Any]] = []
    while True:
        query = table.search().select(columns)
        if where:
            query = query.where(where)
        chunk = query.limit(page).offset(len(rows)).to_list()
        rows.extend(chunk)
        if len(chunk) < page:
            return rows


def _versions() -> dict[str, str]:
    def installed(name: str) -> str:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "-"

    return {
        "lancedb": installed("lancedb"),
        "python": platform.python_version(),
        "worker_openai": package_spec("openai"),
        "worker_tiktoken": package_spec("tiktoken"),
    }


def _fresh_copy(conn: Any, source: str, target: str, input_column: str) -> Any:
    """Replace ``target`` with the plain columns of ``source``: an unbound table."""
    src = conn.open_table(source)
    plain = base_columns(src.schema)
    if input_column not in plain:
        raise ValueError(f"{source} has no plain column {input_column!r} to embed")
    keep = [c for c in dict.fromkeys((*BULK_SCHEMA.names, input_column)) if c in plain]
    logger.info("replacing %s with a fresh copy of %s", target, source)
    return snapshot_table(
        conn, source, target, columns=keep, overwrite=True, page_size=COPY_PAGE
    )


def embed_run(
    cfg: Config,
    *,
    source_table: str = TABLE,
    table_name: str = EMBED_TABLE,
    input_column: str = "text",
    model: str = "",
    dim: int = 0,
    instances: int = 0,
    tpm: int = 0,
    rpm: int = 0,
    max_concurrency: int = 0,
    register_timeout_min: int = 15,
    refresh_timeout_min: int = 240,
    poll_s: float = 5.0,
    report_dir: str = REPORT_DIR,
    search_demo: bool = True,
) -> None:
    run_started = time.perf_counter()
    run_started_ms = int(time.time() * 1000)
    conn = connect(cfg)
    source, target = cfg.table(source_table), cfg.table(table_name)
    if source == target:
        raise ValueError(
            f"--table-name must differ from --source-table: {target} is replaced "
            "on every run"
        )
    if not table_exists(conn, source):
        raise ValueError(f"{source} does not exist; run openai-bulk-ingest first")
    mark = time.perf_counter()
    secrets = openai_secrets(conn, cfg)
    secret_check_s = time.perf_counter() - mark

    mark = time.perf_counter()
    profile = bulk_plan.cluster_profile(conn, instances=instances)
    profile_s = time.perf_counter() - mark
    mark = time.perf_counter()
    table = _fresh_copy(conn, source, target, input_column)
    copy_s = time.perf_counter() - mark
    table = conn.open_table(target)
    table.checkout_latest()
    pending, est_tokens = _pending_tokens(table, "embedding")
    plan = bulk_plan.plan_refresh(
        rows=pending, est_tokens=est_tokens, workers=profile.workers, tpm=tpm, rpm=rpm
    )
    price = PRICE_PER_M_INPUT.get(model or MODEL)
    est_cost = est_tokens * price / 1_000_000 if price is not None else None
    logger.info(
        "cluster: %d workers (%s); plan: %d instances, batch_size %d, %s TPM / %s RPM "
        "(%s), %d tokens per instance-minute, requests up to %d tokens",
        profile.workers,
        profile.source,
        plan.instances,
        plan.batch_size,
        f"{plan.account_tpm:,}",
        f"{plan.account_rpm:,}",
        plan.limits_source,
        plan.share_tpm,
        plan.request_token_cap,
    )
    logger.info(
        "%d rows (~%d tokens) go to %s%s; predicted %.0fs. The rows leave the cluster.",
        pending,
        est_tokens,
        model or MODEL,
        f", about ${est_cost:.4f}" if est_cost is not None else "",
        plan.predicted_s,
    )

    progress_log: list[dict[str, Any]] = []
    bind_ms = int(time.time() * 1000)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_openai_bulk_embedding_udf(cfg, dim=dim),
        initialization=bulk_embedding_initialization(
            model=model,
            instances=plan.instances,
            tpm=tpm,
            rpm=rpm,
            max_concurrency=max_concurrency,
        ),
        inputs={"text": input_column},
        output={c: c for c in BULK_OUTPUT_COLUMNS},
        secrets=secrets,
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
        refresh_options=plan.refresh_options(),
        progress_log=progress_log,
        # Off, or the server starts its own refresh at bind time with default
        # sizing, and it usually wins the race against ours.
        auto_refresh=False,
    )
    logger.info("done: %s", out.summary())

    mark = time.perf_counter()
    job, related = bulk_plan.refresh_jobs(
        conn, out.table_name, since_ms=bind_ms, ours=out.job_id
    )
    is_ours = job is not None and jobs_mod.job_id(job) == out.job_id
    if job is None:
        logger.warning("could not reopen job %s; no job timeline", out.job_id)
    elif not is_ours:
        logger.warning(
            "job %s, not this step's %s, computed the rows (an automatic refresh?); "
            "its sizing was the server's, not the plan's",
            jobs_mod.job_id(job),
            out.job_id,
        )
    automatic = [r["job_id"] for r in related if r["automatic"]]
    if automatic:
        logger.warning(
            "automatic refresh job(s) %s ran on %s although the binding turned "
            "automatic refresh off",
            ", ".join(automatic),
            out.table_name,
        )
    events = jobs_mod.fetch_events(job, limit=10_000) if job is not None else None
    job_info = (
        bulk_plan.job_diagnostics(job, events, progress_log if is_ours else None)
        if job is not None
        else {"job_id": out.job_id, "progress": progress_log}
    )
    job_info["ours"] = is_ours
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    run = {
        "schema_version": bulk_plan.SCHEMA_VERSION,
        "kind": "openai_bulk_embed",
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "params": {
            "source_table": source_table,
            "table_name": table_name,
            "input_column": input_column,
            "model": model or MODEL,
            "dim": dim,
            "instances": instances,
            "tpm": tpm,
            "rpm": rpm,
            "max_concurrency": max_concurrency,
            "poll_s": poll_s,
        },
        "versions": _versions(),
        "cluster": profile.as_dict(),
        "plan": plan.as_dict(),
        "estimate": {"rows": pending, "tokens": est_tokens, "cost_usd": est_cost},
        "ingest": _ingest(Path(report_dir), source),
        "client_timings": {
            "started_ms": run_started_ms,
            "secret_check_s": round(secret_check_s, 2),
            "profile_s": round(profile_s, 2),
            "copy_s": round(copy_s, 2),
            **{k: round(v, 2) for k, v in out.timings.items()},
            "submitted_ms": out.submitted_at_ms,
            "step_s": round(time.perf_counter() - run_started, 2),
        },
        "refresh": {
            "table": out.table_name,
            "columns": out.columns,
            "function": (
                f"{out.function.name}@{out.function.version}" if out.function else None
            ),
            "declared": out.declared,
            "source_table": source,
            "fresh_copy": True,
            "auto_refresh_enabled": False,
            "automatic_jobs": automatic,
            "cloned_from": out.cloned_from,
            "null_counts": out.null_counts,
        },
        "job": job_info,
        "related_jobs": related,
        "step_job_progress": None if is_ours else progress_log,
    }
    run.update(_table_contents(table, input_column, price, search_demo=search_demo))
    run["client_timings"]["collect_s"] = round(time.perf_counter() - mark, 2)
    path = bulk_plan.write_json(
        Path(report_dir) / f"{out.table_name}_{_stamp()}.json", run
    )
    _log_headline(run, path)


def _ingest(report_dir: Path, table: str) -> dict[str, Any] | None:
    path = bulk_plan.ingest_path(report_dir, table)
    if not path.exists():
        return None
    try:
        return bulk_plan.read_json(path)
    except (OSError, ValueError) as exc:
        logger.warning("could not read %s: %s", path, exc)
        return None


def _table_contents(
    table: Any, input_column: str, price: float | None, *, search_demo: bool
) -> dict[str, Any]:
    """The table's shape and contents for the report: batches, tokens, samples, neighbours."""
    count = int(table.count_rows())
    names = table.schema.names
    wanted = ["token_count", "embed_status", SOURCE_TOKENS, *bulk_plan.BATCH_COLUMNS]
    rows = _read_all(table, [c for c in wanted if c in names])
    batches = bulk_plan.batch_records(rows)
    counts = [bulk_plan.as_int(r.get("token_count")) for r in rows]
    statuses = dict(sorted(Counter(str(r.get("embed_status")) for r in rows).items()))
    total_tokens = sum(min(c, MAX_INPUT_TOKENS) for c in counts)
    source = sum(
        bulk_plan.as_int(r.get(SOURCE_TOKENS))
        for r in rows
        if bulk_plan.as_int(r.get("token_count"))
    )
    vectors = (
        table.search().select(["embedding"]).limit(NORM_SAMPLE).to_list()
        if "embedding" in names
        else []
    )
    samples = (
        table.search()
        .select(
            [
                c
                for c in ("id", "url", input_column, "token_count", "embed_status")
                if c in names
            ]
        )
        .limit(SAMPLE_ROWS)
        .to_list()
    )
    for row in samples:
        row[input_column] = bulk_plan.preview(row.get(input_column))
    neighbours: list[dict] = []
    if search_demo and "embedding" in names:
        try:
            neighbours = similarity_demo(
                table,
                vector_column="embedding",
                text_column=input_column,
                extra_columns=("id", "token_count"),
            )
        except Exception as exc:  # noqa: BLE001 - the demo must not lose the run file
            logger.warning("similarity demo failed: %s", exc)
    return {
        "table": {
            "name": getattr(table, "name", None),
            "rows": count,
            "version": _table_version(table),
            "schema": {f.name: str(f.type) for f in table.schema},
            "bound": {
                c: bound_function(table.schema, c) for c in ("embedding",) if c in names
            },
        },
        "batches": batches,
        "rate_limits": bulk_plan.rate_limit_summary(batches),
        "content": {
            "status_counts": statuses,
            "tokens": bulk_plan.token_stats(counts),
            "tokens_sent": total_tokens,
            "source_tokens": source,
            "cost_usd": total_tokens * price / 1_000_000 if price is not None else None,
            "norms": bulk_plan.norm_stats(r.get("embedding") for r in vectors),
            "samples": samples,
            "neighbours": neighbours,
        },
    }


def _log_headline(run: dict[str, Any], path: Path) -> None:
    content = run["content"]
    summary = (run.get("job") or {}).get("summary") or {}
    creation = (run.get("job") or {}).get("creation_ms")
    first = summary.get("first_split_started_at_millis")
    finished = summary.get("finished_at_millis")
    logger.info(
        "embedded %s; %d tokens sent%s; job %s, scheduling %s, %d batches, %d retries",
        ", ".join(f"{k} {v}" for k, v in content["status_counts"].items()) or "nothing",
        content["tokens_sent"],
        f" (about ${content['cost_usd']:.4f})"
        if content["cost_usd"] is not None
        else "",
        f"{(finished - creation) / 1000:.1f}s" if finished and creation else "-",
        f"{(first - creation) / 1000:.1f}s" if first and creation else "-",
        len(run["batches"]),
        run["rate_limits"]["retries"],
    )
    logger.info("run diagnostics -> %s (render with: uv run openai-bulk-report)", path)

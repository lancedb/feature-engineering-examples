"""Step: run a Function that fails on some rows, then inspect the failed job.

Seeds a small ``(id, value)`` table and refreshes a ``score`` column with
:func:`~fe_examples.examples.debugging.faulty.faulty_score`, which raises on
every value divisible by ``fail_every``. Feature Engineering V2 has no
skip-on-error policy in the SDK, so with ``fail_every > 0`` the **expected
outcome is a failed refresh job** — and the step then shows what a user can
inspect: the job id, ``job.failure()``, the ``job.events()`` tail, an
``open_job`` round trip, and the NULL count left in ``score``.

A failing job can take a while: the server retries the refresh (3 attempts)
before it reports failure. Pass ``--fail-every 0`` for the success path.

The binding is done by hand here (``ensure_function`` → ``add_columns`` →
``refresh_column_async`` → ``wait_for_job``) instead of through
``add_function_column`` so the ``Job`` handle is still in scope after the
failure.
"""

from __future__ import annotations

import logging
from datetime import timedelta

import pyarrow as pa

from fe_examples.core import jobs
from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.functions import ensure_function
from fe_examples.core.tables import write_table
from fe_examples.examples.debugging.faulty import build_faulty_udf

logger = logging.getLogger(__name__)

OUTPUT_COLUMN = "score"


def seed_batch(rows: int) -> pa.RecordBatch:
    """``value == id`` for 1..rows, so the error message names the failing rows exactly."""
    ids = list(range(1, rows + 1))
    return pa.record_batch(
        {"id": ids, "value": ids},
        schema=pa.schema([("id", pa.int64()), ("value", pa.int64())]),
    )


def expected_failures(rows: int, fail_every: int) -> list[int]:
    if fail_every <= 0:
        return []
    return [v for v in range(1, rows + 1) if v % fail_every == 0]


def inspect_failure(conn, table, job, *, table_name: str) -> None:
    """Log everything a user can read off a failed refresh job."""
    jid = jobs.job_id(job)
    logger.warning(
        "refresh job %s FAILED — this is the expected outcome of demo-errors: a "
        "raising row fails the whole job (no skip-on-error policy in the SDK). "
        "What you can inspect:",
        jid,
    )
    logger.info("job.id():      %s", jid)
    logger.info("job.state():   %s", jobs.job_status(job))
    logger.info(
        "job.failure(): %s",
        jobs.format_failure(jobs.job_field(job, "failure")) or "(no failure detail)",
    )
    events = jobs.fetch_events(job, limit=50)
    lines = jobs.format_events(events, 50)
    logger.info("job.events(limit=50): %d rows", len(jobs.event_rows(events)))
    for line in lines:
        logger.info("  event: %s", line)
    if jid != "-":
        try:
            reopened = conn.open_job(jid)
        except Exception as exc:  # noqa: BLE001 - the round trip is illustrative
            logger.warning("conn.open_job(%s) failed: %s", jid, exc)
        else:
            detail = jobs.format_detail(
                reopened,
                jobs.fetch_events(reopened, limit=50),
                10,
                table=table_name,
            )
            logger.info("conn.open_job(%s):\n%s", jid, detail)
    table.checkout_latest()
    try:
        nulls = int(table.count_rows(f"`{OUTPUT_COLUMN}` IS NULL"))
        logger.info(
            "%s.%s IS NULL: %d of %d rows (nothing is published from a failed job)",
            table_name,
            OUTPUT_COLUMN,
            nulls,
            int(table.count_rows()),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("count_rows failed: %s", exc)
    logger.info("next: `uv run jobs describe %s` shows the same record", jid)


def run(
    cfg: Config,
    *,
    table_name: str = "debug_demo",
    rows: int = 40,
    fail_every: int = 7,
    register_timeout_min: int = 15,
    refresh_timeout_min: int = 45,
    poll_s: float = 5.0,
    overwrite: bool = True,
) -> None:
    """Seed ``table_name``, refresh the faulty ``score`` column, and report the outcome."""
    from lancedb import col
    from lancedb.exceptions import JobFailedError

    conn = connect(cfg)
    target = cfg.table(table_name)
    table = write_table(conn, target, [seed_batch(rows)], overwrite=overwrite)
    table.checkout_latest()
    failing = expected_failures(rows, fail_every)
    logger.info(
        "seeded %d rows into %s; fail_every=%d -> %s",
        rows,
        target,
        fail_every,
        f"rows {failing} will raise (expect a FAILED job)"
        if failing
        else "no row raises (expect a finished job)",
    )

    fn = ensure_function(
        conn,
        build_faulty_udf(cfg, fail_every=fail_every),
        timeout=timedelta(minutes=register_timeout_min),
        namespace_path=cfg.namespace_path,
    )
    if OUTPUT_COLUMN in set(table.schema.names):
        logger.info(
            "%s already has %s; incremental refresh only", target, OUTPUT_COLUMN
        )
    else:
        logger.info(
            "binding %s@%s -> %s.%s", fn.name, fn.version, target, OUTPUT_COLUMN
        )
        table.add_columns({OUTPUT_COLUMN: fn(value=col("value"))})
    table.checkout_latest()
    job = table.refresh_column_async(OUTPUT_COLUMN)
    logger.info("refresh job %s for %s.%s", jobs.job_id(job), target, OUTPUT_COLUMN)
    try:
        result = jobs.wait_for_job(
            job,
            timeout=timedelta(minutes=refresh_timeout_min),
            poll_s=poll_s,
            label=f"refresh {OUTPUT_COLUMN}",
        )
    except JobFailedError as exc:
        logger.info("JobFailedError: %s", exc)
        inspect_failure(conn, table, job, table_name=target)
        if not failing:
            raise
        return
    if failing:
        logger.warning(
            "the job finished although rows %s should have raised — check whether "
            "the server now skips failing rows",
            failing,
        )
    logger.info("RefreshColumnResult: %s", result)
    table.checkout_latest()
    preview = table.search().select(["id", "value", OUTPUT_COLUMN]).limit(10).to_list()
    logger.info("sample:\n%s", format_sample(preview))

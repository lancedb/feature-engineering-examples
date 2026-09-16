"""Jobs CLI: list, inspect, cancel and follow server-side jobs.

``uv run jobs`` lists the running jobs (``--all`` for every state); the
subcommands take a job id::

    uv run jobs --all
    uv run jobs describe <job_id> [--events 20 | --full-events]
    uv run jobs cancel <job_id> [-y]
    uv run jobs events <job_id> [--limit 1000] [--filter "state = 'claim_complete'"]
    uv run jobs tail <job_id> [--interval 2] [--once]

Rendering lives in ``core/jobs.py`` so the TUI's Jobs pane shows the same text.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import typer

from fe_examples.core.jobs import (
    ACTIVE_STATUSES,
    ALL_STATUSES,
    TERMINAL_STATUSES,
    event_rows,
    fetch_events,
    filter_jobs,
    format_detail,
    format_event,
    format_events,
    format_job_row,
    job_status,
    job_table,
    job_target,
    normalize_status,
    sort_newest_first,
    status_counts,
)
from fe_examples.core.jobs import (
    job_id as job_id_of,
)
from fe_examples.ops._common import (
    config_option,
    db_uri_option,
    log_level_option,
    open_connection,
)

logger = logging.getLogger(__name__)

app = typer.Typer(
    add_completion=False,
    help=__doc__,
    invoke_without_command=True,
    no_args_is_help=False,
)

_HEADER = f"{'STATUS':<9} {'TYPE':<17} {'AGE':>5}  {'CREATED (UTC)':<19}  {'TABLE':<32} JOB ID"


def _open_job_or_exit(conn: Any, cfg: Any, job_id: str) -> Any:
    """``conn.open_job`` or a red message + exit 1 (``JobNotFoundError`` is a ValueError)."""
    try:
        return conn.open_job(job_id)
    except ValueError:
        typer.secho(f"job {job_id} not found on {cfg.db_uri}", fg="red", err=True)
        raise typer.Exit(code=1) from None


def _table_for(conn: Any, job_id: str) -> str | None:
    """The table a job targets, from the listing (a ``Job`` handle carries none)."""
    try:
        for info in conn.list_jobs():
            if job_id_of(info) == job_id:
                table = job_table(info)
                return None if table == "-" else table
    except Exception as exc:  # noqa: BLE001 - cosmetic: the detail shows "-"
        logger.debug("list_jobs failed while resolving the table: %s", exc)
    return None


@app.callback(invoke_without_command=True)
def list_jobs(
    ctx: typer.Context,
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    table: str | None = typer.Option(None, "--table", help="Filter by table name."),
    type_: str | None = typer.Option(
        None, "--type", help="Filter by job type (e.g. function_refresh)."
    ),
    status: str | None = typer.Option(
        None, "--status", help="Filter by state: running|finished|failed|cancelled."
    ),
    show_all: bool = typer.Option(
        False, "--all", help="Show every job (default: only running ones)."
    ),
    limit: int = typer.Option(50, "--limit", help="Max rows to display."),
) -> None:
    """List jobs on the database (defaults to the running ones)."""
    if ctx.invoked_subcommand is not None:
        return

    if status is not None:
        status = normalize_status(status)
        if status not in ALL_STATUSES:
            raise typer.BadParameter(
                f"expected one of {', '.join(ALL_STATUSES)}", param_hint="--status"
            )

    cfg, conn = open_connection(config, db_uri, log_level)
    everything = sort_newest_first(list(conn.list_jobs()))
    if status:
        statuses: list[str] | None = [status]
    elif show_all:
        statuses = None
    else:
        statuses = ACTIVE_STATUSES
    jobs = filter_jobs(everything, table=table, job_type_=type_, statuses=statuses)

    scope = status or ("all" if show_all else "running")
    tally = status_counts(everything) or "no jobs"
    typer.echo(
        f"db_uri: {cfg.db_uri}   filter: {scope}   "
        f"showing: {min(len(jobs), limit)}/{len(jobs)}   ({tally})"
    )
    if not jobs:
        typer.echo("  (no matching jobs)")
        if everything and statuses == ACTIVE_STATUSES:
            typer.echo("  hint: nothing is running; pass --all to see finished jobs")
        return

    typer.echo(_HEADER)
    typer.echo("-" * len(_HEADER))
    for info in jobs[:limit]:
        typer.echo(format_job_row(info))


@app.command()
@app.command("show", hidden=True)
def describe(
    job_id: str = typer.Argument(..., help="Job id to inspect."),
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    events: int = typer.Option(10, "--events", help="Event rows to show (the tail)."),
    full_events: bool = typer.Option(
        False, "--full-events", help="Show every fetched event row."
    ),
) -> None:
    """Print the full record of one job: spec, result, failure and recent events."""
    cfg, conn = open_connection(config, db_uri, log_level)
    job = _open_job_or_exit(conn, cfg, job_id)
    fetched = fetch_events(job, limit=None if full_events else 1000)
    typer.echo(
        format_detail(
            job,
            fetched,
            events_limit=None if full_events else events,
            table=_table_for(conn, job_id),
        )
    )


@app.command()
@app.command("kill", hidden=True)
def cancel(
    job_id: str = typer.Argument(..., help="Job id to cancel."),
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
) -> None:
    """Cancel a running job (``kill`` is an alias)."""
    cfg, conn = open_connection(config, db_uri, log_level)
    job = _open_job_or_exit(conn, cfg, job_id)
    table = _table_for(conn, job_id)
    state = job_status(job)
    target = job_target(job, table)

    if state in TERMINAL_STATUSES:
        typer.echo(f"job {job_id} ({target}) is already {state}; nothing to cancel")
        return
    if not yes:
        typer.confirm(f"Cancel {state} job {job_id} ({target})?", abort=True)

    if not conn.cancel_job(job_id):
        typer.secho(f"the server did not cancel job {job_id}", fg="red", err=True)
        raise typer.Exit(code=1)
    try:
        job.refresh()
    except Exception as exc:  # noqa: BLE001 - the cancel went through; detail is best effort
        logger.debug("refresh after cancel failed: %s", exc)
    typer.secho(f"cancelled job {job_id}", fg="yellow")
    typer.echo(format_detail(job, fetch_events(job), table=table))


@app.command()
def events(
    job_id: str = typer.Argument(..., help="Job id whose events to print."),
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    limit: int = typer.Option(1000, "--limit", help="Max event rows to fetch."),
    filter_: str | None = typer.Option(
        None, "--filter", help="SQL filter on the event rows, e.g. state = 'failed'."
    ),
) -> None:
    """Print a job's event rows (the closest thing to a log)."""
    cfg, conn = open_connection(config, db_uri, log_level)
    job = _open_job_or_exit(conn, cfg, job_id)
    fetched = fetch_events(job, limit=limit, filter=filter_)
    lines = format_events(fetched, None)
    for line in lines:
        typer.echo(line)
    if not lines:
        typer.echo("(no events)")
    typer.echo(
        f"-- {len(lines)} event(s); the server returns at most 1000 rows per "
        "fetch, so narrow with --filter or raise --limit"
    )


@app.command()
def tail(
    job_id: str = typer.Argument(..., help="Job id to follow."),
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    interval: float = typer.Option(2.0, "--interval", help="Poll interval (seconds)."),
    once: bool = typer.Option(
        False, "--once", help="Print the current state once and exit."
    ),
) -> None:
    """Follow a job: print state changes and new events until it is terminal."""
    cfg, conn = open_connection(config, db_uri, log_level)
    job = _open_job_or_exit(conn, cfg, job_id)
    table = _table_for(conn, job_id)
    typer.echo(f"tailing job {job_id} ({job_target(job, table)}) on {cfg.db_uri}")

    printed = 0
    last_state: str | None = None
    fetched = None
    try:
        while True:
            fetched = fetch_events(job, limit=1000)
            rows = event_rows(fetched)
            for row in rows[printed:]:
                typer.echo(f"  {format_event(row)}")
            printed = max(printed, len(rows))

            state = job_status(job)
            if state != last_state:
                typer.secho(f"  [state: {state}]", fg="cyan")
                last_state = state
            if once or state in TERMINAL_STATUSES:
                break
            time.sleep(max(0.5, interval))
            job.refresh()
    except KeyboardInterrupt:
        typer.echo("")
        return

    typer.echo("")
    typer.echo(format_detail(job, fetched, table=table))


if __name__ == "__main__":
    app()

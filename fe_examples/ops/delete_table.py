"""Delete-table CLI: pick one example table and drop it.

Where ``cleanup`` drops every example table in one go, this is the targeted
version: it lists the deletable tables (prefixed, not shared), asks which one to
delete (by name or by its number), and confirms before dropping it::

    uv run delete-table                             # list, pick, confirm
    uv run delete-table fe_examples_images          # confirm only
    uv run delete-table fe_examples_images -y       # no prompts

A name that exists but is not an example table (no prefix, or the shared
``fineweb_edu``) is refused.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import typer

from fe_examples.core.tables import deletable_tables
from fe_examples.ops._common import (
    config_option,
    db_uri_option,
    log_level_option,
    open_connection,
)

logger = logging.getLogger(__name__)

app = typer.Typer(add_completion=False, help=__doc__)


def _row_count(conn: Any, name: str) -> int | None:
    """Row count for ``name``, or ``None`` if the table won't open/count (cosmetic)."""
    try:
        return conn.open_table(name).count_rows()
    except Exception:  # noqa: BLE001 - purely cosmetic
        return None


def _pick_table(names: list[str]) -> str:
    """Print the numbered table list and prompt for one, by name or number."""
    typer.echo("Tables:")
    width = len(str(len(names)))
    for i, name in enumerate(names, start=1):
        typer.echo(f"  {i:>{width}}. {name}")

    choice = typer.prompt("Table to delete (name or number)").strip()
    # Name first, so a table literally called "2" still resolves to itself.
    if choice in names:
        return choice
    if choice.isdigit() and 1 <= int(choice) <= len(names):
        return names[int(choice) - 1]
    typer.secho(f"no such table: {choice!r}", fg="red", err=True)
    raise typer.Exit(code=1)


@app.command()
def run(
    table: str | None = typer.Argument(
        None, help="Table to delete. Omit to pick from the list."
    ),
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
) -> None:
    """Drop a single example table, chosen from the deletable ones."""
    cfg, conn = open_connection(config, db_uri, log_level)
    typer.echo(f"db_uri: {cfg.db_uri}   table prefix: {cfg.table_prefix!r}")

    all_names = sorted(conn.table_names())
    names = deletable_tables(all_names, cfg)

    if table is None:
        if not names:
            typer.echo(f"  (no example tables with prefix {cfg.table_prefix!r})")
            return
        target = _pick_table(names)
    elif table in names:
        target = table
    elif table in all_names:
        typer.secho(
            f"{table} is not an example table (prefix {cfg.table_prefix!r}); "
            "refusing to drop it",
            fg="red",
            err=True,
        )
        raise typer.Exit(code=1)
    else:
        typer.secho(f"no table named {table!r} on {cfg.db_uri}", fg="red", err=True)
        raise typer.Exit(code=1)

    rows = _row_count(conn, target)
    typer.echo(f"  {target}: {rows} rows" if rows is not None else f"  {target}")

    if not yes:
        typer.confirm(f"Are you sure you want to delete {target}?", abort=True)

    conn.drop_table(target)
    typer.secho(f"dropped {target}", fg="yellow")
    logger.info("dropped %s", target)


if __name__ == "__main__":
    app()

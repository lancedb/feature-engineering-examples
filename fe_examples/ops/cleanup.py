"""Cleanup CLI: drop every example table (and, optionally, the example Functions).

Targets are the tables carrying ``cfg.table_prefix`` that are not shared —
``fineweb_edu`` is never dropped, whatever the prefix. ``--functions`` also
drops every catalog entry in the example namespace (``fe_examples`` by
default). Prompts unless ``--yes``; ``--dry-run`` only lists.
"""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from fe_examples.core.tables import deletable_tables, is_protected
from fe_examples.ops._common import (
    config_option,
    db_uri_option,
    log_level_option,
    open_connection,
)
from fe_examples.ops.functions import resolve_namespace

logger = logging.getLogger(__name__)

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def run(
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option("INFO"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
    functions: bool = typer.Option(
        False, "--functions", help="Also drop the example Functions from the catalog."
    ),
    function_namespace: str | None = typer.Option(
        None,
        "--function-namespace",
        help="Catalog namespace to drop from (default: from table_prefix).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List what would be dropped and exit."
    ),
) -> None:
    """Drop the example tables (and optionally the example Functions)."""
    cfg, conn = open_connection(config, db_uri, log_level)

    # deletable_tables already excludes the shared tables; the second filter is
    # belt and braces for the one name that must never go.
    tables = [
        n
        for n in deletable_tables(list(conn.table_names()), cfg)
        if not is_protected(n)
    ]

    # The example Functions live in a namespace now, not behind a dotted name
    # prefix: the server allows only alphanumerics and underscores in a name.
    ns = resolve_namespace(cfg, function_namespace)
    fn_targets: list[tuple[str, str]] = []
    if functions:
        fn_targets = [
            (str(fv.name), str(fv.version))
            for fv in conn.list_functions(namespace_path=ns or None)
        ]

    typer.echo(f"About to drop from {cfg.db_uri} (table prefix {cfg.table_prefix!r}):")
    typer.echo("  tables:")
    for name in tables:
        typer.echo(f"    - {name}")
    if not tables:
        typer.echo("    (none)")
    if functions:
        typer.echo(f"  functions (namespace {'.'.join(ns) or '(root)'}):")
        for name, version in fn_targets:
            typer.echo(f"    - {name}@{version}")
        if not fn_targets:
            typer.echo("    (none)")

    if not tables and not fn_targets:
        typer.echo("nothing to clean up")
        return
    if dry_run:
        typer.echo("dry run — nothing dropped")
        return
    if not yes:
        typer.confirm("Proceed? This permanently deletes them.", abort=True)

    for name in tables:
        try:
            conn.drop_table(name)
            typer.echo(f"dropped {name}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            typer.echo(f"skip {name}: {exc}")
    for name, version in fn_targets:
        try:
            ok = conn.drop_function(name, version=version, namespace_path=ns or None)
            typer.echo(
                f"dropped {name}@{version}"
                if ok
                else f"skip {name}@{version}: not found"
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            typer.echo(f"skip {name}@{version}: {exc}")
    logger.info("cleanup_ok")


if __name__ == "__main__":
    app()

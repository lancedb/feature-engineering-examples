"""Stats CLI: summarize the example tables (rows, versions, schema, computed columns).

Defaults to the prefixed example tables (``--all-tables`` adds the shared ones,
``--table`` names specific tables). Per table: row count, the current version,
the schema with ``ƒ`` markers on computed/Function columns and how many rows
each of those has filled, then a few generic samplers — id values, vector
column stats, and a text preview for caption-like columns.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import pyarrow as pa
import typer

from fe_examples.core.common import format_cell
from fe_examples.core.tables import (
    ComputedColumn,
    computed_columns,
    example_tables,
    schema_lines,
)
from fe_examples.ops._common import (
    config_option,
    db_uri_option,
    log_level_option,
    open_connection,
)

logger = logging.getLogger(__name__)

app = typer.Typer(add_completion=False, help=__doc__)

# Id-like columns, most specific first, used to label samples.
_ID_COLUMNS = ("id", "image_id", "video_id", "doc_id", "product_id", "chunk_id")
# Text columns worth previewing (the outputs of caption/transcribe Functions).
_TEXT_COLUMNS = ("caption", "caption_blip", "transcript", "title")


def _open(conn: Any, name: str) -> Any | None:
    """Open a table by name, or ``None`` if it does not exist."""
    try:
        return conn.open_table(name)
    except Exception:  # noqa: BLE001
        return None


def _version_line(table: Any) -> str:
    """``v3 (3 versions)`` — either half degrades to ``-`` on a backend quirk."""
    try:
        version = table.version
    except Exception:  # noqa: BLE001
        version = None
    try:
        n_versions: int | None = len(table.list_versions())
    except Exception:  # noqa: BLE001
        n_versions = None
    head = f"v{version}" if version is not None else "-"
    return f"{head} ({n_versions} versions)" if n_versions is not None else head


def _report_computed(
    table: Any, computed: dict[str, ComputedColumn], total: int
) -> None:
    """Each computed/Function column with how many rows it has filled."""
    if not computed:
        typer.echo("  computed columns: none yet")
        return
    typer.echo("  computed columns:")
    for col, cc in computed.items():
        try:
            nulls = table.count_rows(f"`{col}` IS NULL")
            typer.echo(f"    ƒ {col} ← {cc.describe()}: filled {total - nulls}/{total}")
        except Exception as exc:  # noqa: BLE001 - backend quirk
            typer.echo(
                f"    ƒ {col} ← {cc.describe()}: (null count unavailable: "
                f"{type(exc).__name__})"
            )


def _report_id_sample(table: Any, id_col: str, total: int) -> None:
    """Show a few values of the table's id column."""
    ids = [r.get(id_col) for r in table.search().select([id_col]).limit(5).to_list()]
    more = f" (+{total - len(ids)} more)" if total > len(ids) else ""
    typer.echo(
        f"  {id_col}s (showing {len(ids)} of {total}): "
        f"{', '.join(format_cell(i) for i in ids)}{more}"
    )


def _report_vector(table: Any, field: pa.Field, sample: int) -> None:
    """Dimension and sampled norms of a fixed-size-list (vector) column."""
    dim = field.type.list_size
    line = f"  {field.name}: {dim}-d {field.type.value_type}"
    rows = table.search().select([field.name]).limit(max(sample, 1)).to_list()
    vectors = [r[field.name] for r in rows if r.get(field.name) is not None]
    if vectors:
        norms = [math.sqrt(sum(float(x) * float(x) for x in v)) for v in vectors]
        line += (
            f" · norms of {len(norms)} sampled: min={min(norms):.3f} "
            f"max={max(norms):.3f} avg={sum(norms) / len(norms):.3f}"
        )
    else:
        line += " · no filled rows in the sample"
    typer.echo(line)


def _report_text_sample(table: Any, schema: pa.Schema, sample: int) -> None:
    """Preview a few values of the first caption-like string column."""
    if sample <= 0:
        return
    names = list(schema.names)
    text_col = next(
        (
            c
            for c in _TEXT_COLUMNS
            if c in names
            and (
                pa.types.is_string(schema.field(c).type)
                or pa.types.is_large_string(schema.field(c).type)
            )
        ),
        None,
    )
    if text_col is None:
        return
    id_cols = [c for c in _ID_COLUMNS if c in names][:1]
    preview = table.search().select([*id_cols, text_col]).limit(sample).to_list()
    typer.echo(f"  {text_col} sample:")
    for i, r in enumerate(preview):
        ident = format_cell(r.get(id_cols[0])) if id_cols else f"#{i}"
        typer.echo(f"    {ident or '?'}: {format_cell(r.get(text_col))!r}")


def _summarize_table(table: Any, sample: int = 5) -> None:
    """Summarize any table: rows, version, schema, computed columns, samplers."""
    schema = table.schema
    names = list(schema.names)
    computed = computed_columns(schema)
    total = table.count_rows()
    typer.echo(f"  rows: {total}")
    typer.echo(f"  version: {_version_line(table)}")
    typer.echo("  schema:")
    for line in schema_lines(schema, computed):
        typer.echo(f"    {line}")
    _report_computed(table, computed, total)

    id_col = next((c for c in _ID_COLUMNS if c in names), None)
    if id_col:
        _report_id_sample(table, id_col, total)
    for field in schema:
        if pa.types.is_fixed_size_list(field.type):
            _report_vector(table, field, sample)
    _report_text_sample(table, schema, sample)


@app.command()
def run(
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    table: list[str] = typer.Option(
        None,
        "--table",
        help="Table to summarize (repeatable). Default: the prefixed example tables.",
    ),
    sample: int = typer.Option(5, "--sample", help="Rows to sample (0 to skip)."),
    all_tables: bool = typer.Option(
        False, "--all-tables", help="Also summarize the shared tables (fineweb_edu)."
    ),
) -> None:
    """Print stats for one or more tables (defaults to the example tables)."""
    cfg, conn = open_connection(config, db_uri, log_level)
    typer.echo(f"db_uri: {cfg.db_uri}   table prefix: {cfg.table_prefix!r}")

    names = list(table or [])
    if not names:
        prefixed, shared = example_tables(list(conn.table_names()), cfg)
        names = prefixed + (shared if all_tables else [])
        if not names:
            typer.echo(f"  (no example tables with prefix {cfg.table_prefix!r})")
            return

    for name in names:
        typer.echo(f"\n[{name}]")
        opened = _open(conn, name)
        if opened is None:
            typer.echo("  (table not found)")
        else:
            _summarize_table(opened, sample)


if __name__ == "__main__":
    app()

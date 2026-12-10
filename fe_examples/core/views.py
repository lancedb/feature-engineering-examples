"""Views that expand one source row into many (1 → N).

lancedb 0.41 lets a registered Function sit in a view's ``FROM`` position, where
it yields **one row per element it returns**::

    SELECT columns
    FROM [ns.]table [, function(args) AS alias | , UNNEST(column) AS alias]
    [WHERE predicate] [GROUP BY expr, ...] [LIMIT n]

That is the chunker primitive geneva spelled ``@geneva.chunker`` +
``create_udtf_view``. Feature Engineering V2 M1 had no equivalent, which is why
the video example was deferred: chunking a video into clips is a 1 → N table
function, and a scalar Function cannot produce a clips table.

A Function used this way returns a **list** (``list_of_struct(...)``); each
element becomes a row and the alias exposes that element's fields. The
materialized form is an ordinary table — it appears in ``table_names`` and
accepts Function columns of its own — so per-clip features bind to it directly.

``create_expanded_view`` registers the Function, issues the DDL, and falls back
from ``CREATE MATERIALIZED VIEW`` to ``CREATE VIEW`` when the server refuses the
materialized form.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from fe_examples.core.config import Config
from fe_examples.core.functions import ensure_function

logger = logging.getLogger(__name__)

# The server reports a refused materialized view by naming it with one of these;
# a plain view is then the remote form (``create_view`` is Cloud/Enterprise only,
# while the native layer still carries a "materialized views are supported only
# on local databases" path). Naming it alone is not a refusal: a view that
# failed while filling names it too, and must not turn into a plain view.
_MATERIALIZED_REFUSED = (
    "supported only",
    "not supported",
    "unsupported",
    "unrecognized",
    "syntax error",
)


def quote_identifier(name: str) -> str:
    """A SQL identifier, backtick-quoted only when it has to be.

    Bare lowercase names pass through so the stored query reads the way it was
    written; anything else is quoted, with embedded backticks doubled.
    """
    if name and all(c == "_" or c.islower() or c.isdigit() for c in name):
        return name
    return "`" + name.replace("`", "``") + "`"


def qualified_function(name: str, namespace_path: list[str] | None = None) -> str:
    """A Function reference for SQL: ``namespace.name``, dotted as SQL expects.

    The dot is a *path separator here*, not part of the name — which is exactly
    why the catalog refuses it inside one.
    """
    parts = [*(namespace_path or []), name]
    return ".".join(quote_identifier(part) for part in parts)


def expanded_view_sql(
    *,
    view_name: str,
    source_table: str,
    function_name: str,
    arguments: list[str],
    alias: str,
    select: list[str] | None = None,
    where: str | None = None,
    limit: int | None = None,
    materialized: bool = True,
) -> str:
    """The ``CREATE [MATERIALIZED] VIEW`` statement for a 1 → N expansion.

    ``arguments`` are source columns bound to the Function's parameters, in
    parameter order. ``select`` is the projection — source columns, or
    ``alias.field`` for a field of each produced element; ``None`` selects
    ``*``, which the grammar requires to be the only column selected.
    """
    if not arguments:
        raise ValueError("a Function in FROM position needs at least one argument")
    if not alias:
        raise ValueError("a Function in FROM position needs an alias")
    columns = ", ".join(select) if select else "*"
    args = ", ".join(quote_identifier(a) for a in arguments)
    kind = "MATERIALIZED VIEW" if materialized else "VIEW"
    # S608: this is DDL, not a query over user input. Identifiers come from the
    # config and step parameters and go through quote_identifier; the Function
    # name is the one the catalog returned.
    sql = (
        f"CREATE {kind} {quote_identifier(view_name)} AS "  # noqa: S608
        f"SELECT {columns} "
        f"FROM {quote_identifier(source_table)}, "
        f"{function_name}({args}) AS {quote_identifier(alias)}"
    )
    if where:
        sql += f" WHERE {where}"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return sql


def is_materialized_refusal(exc: Exception) -> bool:
    """Whether ``exc`` reads as "this server will not materialize that view"."""
    text = str(exc).lower()
    return "materialized" in text and any(m in text for m in _MATERIALIZED_REFUSED)


@dataclass(frozen=True)
class ViewOutcome:
    """What ``create_expanded_view`` produced."""

    view_name: str
    materialized: bool
    rows: int
    source_rows: int
    sql: str
    elapsed_s: float

    def summary(self) -> str:
        kind = "materialized view" if self.materialized else "view"
        fan = (
            f"{self.source_rows} -> {self.rows}" if self.source_rows else f"{self.rows}"
        )
        return f"{self.view_name}: {kind}, {fan} rows in {self.elapsed_s:.1f}s"


def _row_count(conn: Any, name: str) -> int:
    try:
        return int(conn.open_table(name).count_rows())
    except Exception as exc:  # noqa: BLE001 - a count is reporting only
        logger.debug("count_rows(%s) failed: %s", name, exc)
        return 0


def create_expanded_view(
    *,
    conn: Any,
    cfg: Config,
    view_name: str,
    source_table: str,
    udf_def: Any,
    arguments: list[str],
    alias: str,
    select: list[str] | None = None,
    where: str | None = None,
    limit: int | None = None,
    register_timeout: timedelta | None = None,
    materialized: bool = True,
    reuse_function: bool = True,
) -> ViewOutcome:
    """Register ``udf_def`` and expand ``source_table`` through it into a view.

    Re-runnable: an existing view of the same name is left alone and reported
    as-is, since a view has no replace (changing one is a drop then a create).
    """
    register_timeout = register_timeout or timedelta(minutes=cfg.register_timeout_min)
    start = time.perf_counter()
    source_rows = _row_count(conn, source_table)

    if view_name in set(conn.table_names()):
        # A view has no replace, so this run's options (the Function and its
        # arguments) do not reach it. Say so loudly: a changed option would
        # otherwise appear to do nothing.
        logger.warning(
            "%s already exists, so it is left as it is and this run's options do "
            "not apply to it. To rebuild it: uv run delete-table %s, then run "
            "this step again.",
            view_name,
            view_name,
        )
        return ViewOutcome(
            view_name=view_name,
            materialized=materialized,
            rows=_row_count(conn, view_name),
            source_rows=source_rows,
            sql="",
            elapsed_s=time.perf_counter() - start,
        )

    fn = ensure_function(
        conn,
        udf_def,
        timeout=register_timeout,
        reuse=reuse_function,
        namespace_path=cfg.namespace_path,
    )
    logger.info("expanding %s through %s@%s", source_table, fn.name, fn.version)

    def _issue(as_materialized: bool) -> str:
        sql = expanded_view_sql(
            view_name=view_name,
            source_table=source_table,
            function_name=qualified_function(
                fn.name, list(getattr(fn, "namespace_path", ()) or [])
            ),
            arguments=arguments,
            alias=alias,
            select=select,
            where=where,
            limit=limit,
            materialized=as_materialized,
        )
        logger.info("%s", sql)
        result = conn.execute_query(sql)
        # The reader returns once the stream opens, and dropping it unread can
        # stop the statement: read to the end, so the view is complete (and any
        # error surfaces) before its rows are counted.
        if result is not None and hasattr(result, "read_all"):
            result.read_all()
        return sql

    try:
        sql, made_materialized = _issue(materialized), materialized
    except Exception as exc:
        if not (materialized and is_materialized_refusal(exc)):
            raise
        logger.warning("materialized view refused (%s); creating a plain view", exc)
        sql, made_materialized = _issue(False), False

    return ViewOutcome(
        view_name=view_name,
        materialized=made_materialized,
        rows=_row_count(conn, view_name),
        source_rows=source_rows,
        sql=sql,
        elapsed_s=time.perf_counter() - start,
    )

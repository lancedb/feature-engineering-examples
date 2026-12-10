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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from fe_examples.core.config import Config
from fe_examples.core.functions import ensure_function
from fe_examples.core.tables import table_exists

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


def function_view_sql(
    *,
    view_name: str,
    source_table: str,
    function_name: str,
    arguments: list[str],
    output: str,
    select: list[str] | None = None,
    where: str | None = None,
    limit: int | None = None,
    materialized: bool = True,
) -> str:
    """The ``CREATE [MATERIALIZED] VIEW`` statement for a Function in SELECT position.

    One row per source row: ``select`` source columns, then the Function's
    result as ``output``. This is how a Function feature reaches a materialized
    view, which refuses Function columns of its own (server 1.17: "include
    the Function call in the view's SELECT query instead").
    """
    if not arguments:
        raise ValueError("a Function call needs at least one argument")
    if not output:
        raise ValueError("a Function call in SELECT needs an output column name")
    args = ", ".join(quote_identifier(a) for a in arguments)
    columns = [
        *(quote_identifier(c) for c in select or ()),
        f"{function_name}({args}) AS {quote_identifier(output)}",
    ]
    kind = "MATERIALIZED VIEW" if materialized else "VIEW"
    # S608: DDL, not a query over user input; see expanded_view_sql.
    sql = (
        f"CREATE {kind} {quote_identifier(view_name)} AS "  # noqa: S608
        f"SELECT {', '.join(columns)} "
        f"FROM {quote_identifier(source_table)}"
    )
    if where:
        sql += f" WHERE {where}"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return sql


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

    def sql_for(function_name: str, as_materialized: bool) -> str:
        return expanded_view_sql(
            view_name=view_name,
            source_table=source_table,
            function_name=function_name,
            arguments=arguments,
            alias=alias,
            select=select,
            where=where,
            limit=limit,
            materialized=as_materialized,
        )

    return _create_view(
        conn=conn,
        cfg=cfg,
        view_name=view_name,
        source_table=source_table,
        udf_def=udf_def,
        sql_for=sql_for,
        verb="expanding",
        register_timeout=register_timeout,
        materialized=materialized,
        reuse_function=reuse_function,
    )


def create_function_view(
    *,
    conn: Any,
    cfg: Config,
    view_name: str,
    source_table: str,
    udf_def: Any,
    arguments: list[str],
    output: str,
    select: list[str] | None = None,
    where: str | None = None,
    limit: int | None = None,
    register_timeout: timedelta | None = None,
    materialized: bool = True,
    reuse_function: bool = True,
) -> ViewOutcome:
    """Register ``udf_def`` and create a view of ``source_table`` with its result.

    The Function sits in the view's SELECT (see :func:`function_view_sql`):
    the way to put a Function feature on a materialized view. A SQL call
    passes no initialization values, so the Function runs with its defaults;
    bake any other setting into the registered version. Re-runnable like
    :func:`create_expanded_view`.
    """

    def sql_for(function_name: str, as_materialized: bool) -> str:
        return function_view_sql(
            view_name=view_name,
            source_table=source_table,
            function_name=function_name,
            arguments=arguments,
            output=output,
            select=select,
            where=where,
            limit=limit,
            materialized=as_materialized,
        )

    return _create_view(
        conn=conn,
        cfg=cfg,
        view_name=view_name,
        source_table=source_table,
        udf_def=udf_def,
        sql_for=sql_for,
        verb="projecting",
        register_timeout=register_timeout,
        materialized=materialized,
        reuse_function=reuse_function,
    )


def _create_view(
    *,
    conn: Any,
    cfg: Config,
    view_name: str,
    source_table: str,
    udf_def: Any,
    sql_for: Callable[[str, bool], str],
    verb: str,
    register_timeout: timedelta | None,
    materialized: bool,
    reuse_function: bool,
) -> ViewOutcome:
    """Leave an existing view alone, else register the Function and issue ``sql_for``.

    ``sql_for(function_name, materialized)`` builds the DDL. A refused
    materialized view falls back to a plain one.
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

    # Before registering: a registration can bake a worker env for many
    # minutes, and the CREATE would only then find the source missing.
    if not table_exists(conn, source_table):
        raise ValueError(
            f"{source_table} does not exist, so there is nothing to build "
            f"{view_name} from. Run the step that creates it first."
        )

    fn = ensure_function(
        conn,
        udf_def,
        timeout=register_timeout,
        reuse=reuse_function,
        namespace_path=cfg.namespace_path,
    )
    logger.info("%s %s through %s@%s", verb, source_table, fn.name, fn.version)
    function_name = qualified_function(
        fn.name, list(getattr(fn, "namespace_path", ()) or [])
    )

    def _issue(as_materialized: bool) -> str:
        sql = sql_for(function_name, as_materialized)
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

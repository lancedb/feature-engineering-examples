"""The one column-computation flow every example step uses.

Replaces the Geneva ``backfill`` runner. Two entry points:

* :func:`add_computed_columns` — declare SQL expression columns
  (``add_columns(computed=...)``) and refresh them.
* :func:`add_function_column` — register a Function (or reuse it), bind it to
  input columns, declare the output column(s), and refresh.

Both are incremental: ``refresh_column_async`` computes only rows whose value
is still NULL, so re-running a step fills whatever landed since the last run.

What the server allows (see README "What changed vs Geneva"; probed on
``db://demos``, server 1.17.0-beta.0 / lancedb 0.43.0-beta.8, 2026-12-17):

* columns can be added in any order: SQL computed columns and further
  Function columns are accepted on a table that already has a Function
  column, so the old schema freeze is gone;
* a Function can read a computed column, SQL or Function output
  (``inc(n2)`` over ``n2 = n * 2``, then ``inc(n3)`` over that). A row whose
  computed input is still NULL is skipped, whatever the parameter's
  nullability, and its output stays NULL until a later refresh;
* ``drop_columns`` works, except on a column another binding reads;
* ``computed_first`` still declares SQL columns before the binding, now
  because the Function may read them, not because they cannot come later.

The clone fallback (``on_binding_conflict: clone`` → snapshot into
``<table>__<column>``) handles a server that refuses a second binding. The
cluster above no longer does, so it is a safety net for older servers.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from fe_examples.core import jobs as jobs_mod
from fe_examples.core.config import Config
from fe_examples.core.functions import ensure_function
from fe_examples.core.tables import (
    base_columns,
    bound_function,
    bound_initialization,
    snapshot_table,
    table_exists,
)
from fe_examples.core.types import output_columns

logger = logging.getLogger(__name__)

_CONFLICT_MARKER = "registered function bindings"


class FunctionBindingConflict(RuntimeError):
    """The server refused a schema change because the table already has a Function column."""


def is_binding_conflict(exc: BaseException) -> bool:
    return _CONFLICT_MARKER in str(exc).lower()


@dataclass
class RefreshOutcome:
    table_name: str
    columns: list[str]
    function: Any = None  # FunctionVersion when a Function was bound
    job_id: str | None = None
    result: Any = None  # RefreshColumnResult
    null_counts: dict[str, int] = field(default_factory=dict)
    declared: bool = False  # False = columns existed; incremental refresh only
    cloned_from: str | None = None
    elapsed_s: float = 0.0
    # Client-side phase timings (register_s, bind_s, refresh_s) and when the
    # refresh was submitted, for run reports.
    timings: dict[str, float] = field(default_factory=dict)
    submitted_at_ms: int | None = None

    def summary(self) -> str:
        r = self.result
        bits = [f"table {self.table_name}", f"columns {', '.join(self.columns)}"]
        if self.cloned_from:
            bits.append(f"cloned from {self.cloned_from}")
        if self.function is not None:
            bits.append(f"function {self.function.name}@{self.function.version}")
        if self.job_id:
            bits.append(f"job {self.job_id}")
        if r is not None:
            bits.append(
                f"rows_assigned {r.rows_assigned} rows_failed {r.rows_failed} "
                f"rows_remaining {r.rows_remaining} source_version {r.source_version} "
                f"published_version {r.published_version}"
            )
        if self.null_counts:
            bits.append(
                "nulls " + " ".join(f"{k}={v}" for k, v in self.null_counts.items())
            )
        bits.append(f"{self.elapsed_s:.1f}s")
        return " | ".join(bits)


def _null_counts(table: Any, columns: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in columns:
        try:
            counts[c] = int(table.count_rows(f"`{c}` IS NULL"))
        except Exception as exc:  # noqa: BLE001 - a filter failure must not hide the result
            logger.warning("count_rows(`%s` IS NULL) failed: %s", c, exc)
    return counts


def _refresh(
    table: Any,
    column: str,
    *,
    timeout: timedelta,
    poll_s: float,
    options: dict[str, Any] | None = None,
    progress_log: list[dict[str, Any]] | None = None,
) -> tuple[str | None, Any]:
    """Kick off ``refresh_column_async`` and wait, logging failure detail on the way out.

    ``options`` are passed through to ``refresh_column_async`` (``batch_size``,
    ``max_executor_processes_per_worker``…); ``progress_log`` collects the
    job's progress snapshots (see :func:`fe_examples.core.jobs.sample_progress`).
    """
    from lancedb.exceptions import JobFailedError

    table.checkout_latest()
    if options:
        logger.info("refresh options for %s: %s", column, options)
    job = table.refresh_column_async(column, **(options or {}))
    jid = jobs_mod.job_field(job, "id")
    logger.info("refresh job %s for column %s", jid, column)
    try:
        result = jobs_mod.wait_for_job(
            job,
            timeout=timeout,
            poll_s=poll_s,
            label=f"refresh {column}",
            progress_log=progress_log,
        )
    except JobFailedError:
        failure = jobs_mod.format_failure(jobs_mod.job_field(job, "failure"))
        logger.error("refresh job %s failed: %s", jid, failure or "(no failure detail)")
        for line in jobs_mod.format_events(jobs_mod.fetch_events(job, limit=1000), 20):
            logger.error("  event: %s", line)
        raise
    table.checkout_latest()
    return jid, result


def add_computed_columns(
    *,
    conn: Any,
    table_name: str,
    exprs: dict[str, str],
    timeout: timedelta,
    poll_s: float = 5.0,
) -> list[RefreshOutcome]:
    """Declare the missing SQL computed columns in ``exprs`` (in order) and refresh each.

    ``exprs`` is ``{column: DataFusion expression}``; dict order is dependency
    order, so a later expression may reference an earlier column, including a
    Function column. Columns that already exist are only refreshed
    (incremental). A table with Function columns accepts new SQL columns; an
    older server that refuses them raises :class:`FunctionBindingConflict`.
    """
    table = conn.open_table(table_name)
    table.checkout_latest()
    existing = set(table.schema.names)
    missing = {k: v for k, v in exprs.items() if k not in existing}
    if missing:
        logger.info("declaring computed columns on %s: %s", table_name, missing)
        try:
            table.add_columns(computed=missing)
        except Exception as exc:
            if is_binding_conflict(exc):
                raise FunctionBindingConflict(str(exc)) from exc
            raise
        table.checkout_latest()
    outcomes = []
    for column in exprs:
        start = time.perf_counter()
        jid, result = _refresh(table, column, timeout=timeout, poll_s=poll_s)
        out = RefreshOutcome(
            table_name=table_name,
            columns=[column],
            job_id=jid,
            result=result,
            null_counts=_null_counts(table, [column]),
            declared=column in missing,
            elapsed_s=time.perf_counter() - start,
        )
        logger.info(out.summary())
        outcomes.append(out)
    return outcomes


def _bind(
    fn: Any,
    inputs: dict[str, str],
    output: str | dict[str, str],
    udf_def: Any,
    initialization: dict[str, Any] | None = None,
):
    """Build the ``add_columns`` argument for a Function binding.

    Returns ``(transforms, columns)``: scalar → ``{output: app}``; named struct
    with a ``dict`` output → the bare renamed application (sibling columns);
    named struct with a ``str`` output → one struct column.

    ``initialization`` are the class Function's initialization fields: constants
    of *this* binding, fixed for every row, passed beside the column references.
    """
    from lancedb import col

    values = dict(initialization or {})
    clash = sorted(set(values) & set(inputs))
    if clash:
        raise ValueError(
            f"{clash} are both bound to columns and given as initialization values"
        )
    app = fn(**{param: col(column) for param, column in inputs.items()}, **values)
    if isinstance(output, dict):
        renamed = app.rename(columns=output)
        return renamed, [output.get(f, f) for f in output_columns(udf_def, "")]
    return {output: app}, [output]


class StaleFunctionBinding(RuntimeError):
    """The column exists but is bound to a different Function version."""


_DEFAULT_REMEDY = "Drop the table and re-ingest, then run this step again."


def _describe_settings(values: dict[str, Any]) -> str:
    if not values:
        return "the defaults"
    return ", ".join(f"{k}={v!r}" for k, v in sorted(values.items()))


def _check_binding_is_current(
    table: Any,
    columns: list[str],
    fn: Any,
    table_name: str,
    remedy: str = _DEFAULT_REMEDY,
    initialization: dict[str, Any] | None = None,
) -> None:
    """Refuse to refresh a column bound to a Function version we did not build.

    Re-running a step is meant to be an incremental refresh, which is why an
    existing column skips the binding. But a Function has no rebind: if its
    source or environment changed, registration produces a *new* version while
    the column stays bound to the old one. Refreshing then silently re-runs the
    old body — the change appears to have no effect, with only an INFO line to
    explain it. That is worse than failing, so this fails.

    The same goes for the binding's initialization values (a model, a
    checkpoint): they are fixed when the column is declared, not part of the
    Function version, so a run that asks for others would refresh with the old
    ones and report the new ones.
    """
    current = f"{fn.name}@{fn.version}"
    wanted = {k: v for k, v in (initialization or {}).items() if v not in (None, "")}
    for column in columns:
        bound = bound_function(table.schema, column)
        if bound is not None and bound != current:
            raise StaleFunctionBinding(
                f"{table_name}.{column} is bound to {bound}, but this step built "
                f"{current}. A Function column cannot be rebound and cannot be "
                f"dropped, so the refresh would re-run {bound} and your change "
                f"would appear to do nothing. {remedy}"
            )
        settings = bound_initialization(table.schema, column)
        if settings is not None and settings != wanted:
            raise StaleFunctionBinding(
                f"{table_name}.{column} is bound with {_describe_settings(settings)}, "
                f"but this run asked for {_describe_settings(wanted)}. A binding's "
                "settings are fixed when its column is declared, so the refresh "
                "would use the bound ones. Run with the bound settings for an "
                f"incremental refresh, or start over: {remedy}"
            )


def add_function_column(
    *,
    conn: Any,
    cfg: Config,
    table_name: str,
    udf_def: Any,
    inputs: dict[str, str],
    output: str | dict[str, str],
    initialization: dict[str, Any] | None = None,
    computed_first: dict[str, str] | None = None,
    register_timeout: timedelta | None = None,
    refresh_timeout: timedelta | None = None,
    poll_s: float = 5.0,
    on_conflict: str | None = None,
    clone_columns: list[str] | None = None,
    reuse_function: bool = True,
    secrets: list[Any] | None = None,
    stale_remedy: str | None = None,
    refresh_options: dict[str, Any] | None = None,
    progress_log: list[dict[str, Any]] | None = None,
    auto_refresh: bool | None = None,
    _cloned_from: str | None = None,
) -> RefreshOutcome:
    """Register ``udf_def``, bind it on ``table_name``, declare the column(s), refresh.

    ``inputs`` maps Function parameter → table column. ``initialization``
    supplies a class Function's initialization fields — per-binding constants
    such as a model id. ``output`` is the column name for a scalar (or a single
    struct column), or ``{result_field: column}`` to expand a named-struct
    output into sibling columns. ``computed_first``
    SQL columns are declared (and refreshed) before the binding, so ``inputs``
    may name them. If the target columns already exist the binding is
    skipped and only the incremental refresh runs. ``secrets`` are the
    ``EnvVarSecret`` bindings the Function is registered with (see
    ``fe_examples.core.secrets``). ``stale_remedy`` replaces the generic advice
    when a column is bound to an older version, for steps that offer a better
    way out (``--reset``). ``refresh_options`` go to ``refresh_column_async``
    for the Function column (not for ``computed_first``), and ``progress_log``
    collects that job's progress snapshots. ``auto_refresh`` is the binding's
    ``auto_refresh_enabled`` (``None`` = the server default, on). With it on, the
    server starts its own refresh of the new column as soon as it is declared,
    with default sizing, racing the one this function submits; pass ``False``
    when the refresh options must apply.
    """
    register_timeout = register_timeout or timedelta(minutes=cfg.register_timeout_min)
    refresh_timeout = refresh_timeout or timedelta(minutes=cfg.refresh_timeout_min)
    policy = (on_conflict or cfg.on_binding_conflict).lower()
    start = time.perf_counter()

    table = conn.open_table(table_name)
    table.checkout_latest()
    if computed_first:
        add_computed_columns(
            conn=conn,
            table_name=table_name,
            exprs=computed_first,
            timeout=refresh_timeout,
            poll_s=poll_s,
        )
        table = conn.open_table(table_name)
        table.checkout_latest()

    mark = time.perf_counter()
    fn = ensure_function(
        conn,
        udf_def,
        timeout=register_timeout,
        reuse=reuse_function,
        namespace_path=cfg.namespace_path,
        secrets=secrets,
    )
    timings = {"register_s": time.perf_counter() - mark}
    mark = time.perf_counter()
    transforms, columns = _bind(fn, inputs, output, udf_def, initialization)

    existing = set(table.schema.names)
    declared = False
    if all(c in existing for c in columns):
        _check_binding_is_current(
            table,
            columns,
            fn,
            table_name,
            stale_remedy or _DEFAULT_REMEDY,
            initialization,
        )
        logger.info(
            "columns %s exist on %s; incremental refresh only", columns, table_name
        )
    elif any(c in existing for c in columns):
        raise RuntimeError(
            f"{table_name} has some but not all of {columns}, so this step cannot "
            "bind them; drop the table and re-ingest"
        )
    else:
        logger.info(
            "binding %s@%s -> %s on %s", fn.name, fn.version, columns, table_name
        )
        try:
            if auto_refresh is None:
                table.add_columns(transforms)
            else:
                table.add_columns(transforms, auto_refresh_enabled=bool(auto_refresh))
            declared = True
        except Exception as exc:
            if not is_binding_conflict(exc):
                raise
            if policy != "clone":
                raise FunctionBindingConflict(
                    f"{table_name} already has a Function column and refused another: {exc}. "
                    "Set on_binding_conflict: clone, or drop the table and re-ingest."
                ) from exc
            clone = f"{table_name}__{columns[0]}"
            if table_exists(conn, clone) and set(columns) <= set(
                conn.open_table(clone).schema.names
            ):
                # An earlier run already cloned and bound here. Snapshotting
                # again would wipe its results and recompute every row (paid
                # ones, for the OpenAI steps); refresh the clone incrementally.
                logger.warning(
                    "%s refused a second Function binding (%s); refreshing the "
                    "existing clone %s (it holds the rows %s had when it was "
                    "cloned; re-ingesting %s drops it)",
                    table_name,
                    exc,
                    clone,
                    table_name,
                    table_name,
                )
            else:
                logger.warning(
                    "%s refused a second Function binding (%s); snapshotting base "
                    "columns into %s and binding there",
                    table_name,
                    exc,
                    clone,
                )
                snapshot_table(
                    conn,
                    table_name,
                    clone,
                    columns=clone_columns or base_columns(table.schema),
                    overwrite=True,
                )
            return add_function_column(
                conn=conn,
                cfg=cfg,
                table_name=clone,
                udf_def=udf_def,
                inputs=inputs,
                output=output,
                initialization=initialization,
                register_timeout=register_timeout,
                refresh_timeout=refresh_timeout,
                poll_s=poll_s,
                on_conflict="fail",
                reuse_function=reuse_function,
                secrets=secrets,
                stale_remedy=stale_remedy,
                refresh_options=refresh_options,
                progress_log=progress_log,
                auto_refresh=auto_refresh,
                _cloned_from=table_name,
            )
        table.checkout_latest()
    timings["bind_s"] = time.perf_counter() - mark

    mark = time.perf_counter()
    submitted_at_ms = int(time.time() * 1000)
    jid, result = _refresh(
        table,
        columns[0],
        timeout=refresh_timeout,
        poll_s=poll_s,
        options=refresh_options,
        progress_log=progress_log,
    )
    null_counts = _null_counts(table, columns)
    # Bug-bash probe: a struct binding is refreshed through its first sibling.
    # If another sibling is still entirely NULL, try refreshing it by name too.
    total = None
    for c, n in null_counts.items():
        if c == columns[0] or n == 0:
            continue
        if total is None:
            total = int(table.count_rows())
        if n == total and total > 0:
            logger.warning(
                "sibling column %s still all-NULL after refreshing %s; refreshing it directly",
                c,
                columns[0],
            )
            _refresh(
                table,
                c,
                timeout=refresh_timeout,
                poll_s=poll_s,
                options=refresh_options,
            )
            null_counts[c] = int(table.count_rows(f"`{c}` IS NULL"))
    timings["refresh_s"] = time.perf_counter() - mark

    out = RefreshOutcome(
        table_name=table_name,
        columns=columns,
        function=fn,
        job_id=jid,
        result=result,
        null_counts=null_counts,
        declared=declared,
        cloned_from=_cloned_from,
        elapsed_s=time.perf_counter() - start,
        timings=timings,
        submitted_at_ms=submitted_at_ms,
    )
    logger.info(out.summary())
    return out

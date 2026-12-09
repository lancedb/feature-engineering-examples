"""The app's database layer: the target, one cached connection, cached reads.

Streamlit reruns a page on every click, so every read the pages make goes
through ``st.cache_data`` keyed by the *target* — ``(config path, db_uri, config
mtime)`` — plus the read's own arguments. Two consequences, both deliberate:

* changing the config or ``db_uri`` in the sidebar changes every key, so a page
  can never show one database's listing while pointed at another (the TUI
  needs an epoch counter for this; here it falls out of the cache key);
* a **Refresh** button, a mutation, or a finished run calls :func:`clear_reads`
  so the next render reads the database again.

Mutations (cancel a job, drop a Function version, drop a table) go straight to
the connection, as the TUI's do; steps and the Stats/Cleanup tools run as
subprocesses (:mod:`fe_examples.app.runner`).

``load_config`` and ``connect`` are module attributes on purpose: tests point
them at fakes.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import streamlit as st

from fe_examples.app import catalog
from fe_examples.app.model import default_columns, fill_groups
from fe_examples.app.runner import RunRegistry
from fe_examples.core.common import connect
from fe_examples.core.config import Config, load_config
from fe_examples.core.functions import function_source_digest
from fe_examples.core.jobs import (
    TERMINAL_STATUSES,
    age,
    created_ms,
    fetch_events,
    format_detail,
    format_ms,
    job_id,
    job_status,
    job_table,
    job_target,
    job_type,
    progress_summary,
    sort_newest_first,
)
from fe_examples.core.tables import (
    ComputedColumn,
    computed_columns,
    deletable_tables,
    example_tables,
    schema_lines,
)
from fe_examples.ops.functions import (
    function_created,
    function_image,
    function_name,
    function_namespace,
    function_state,
    function_version,
    newest_first,
)

LOG_LEVELS = ("INFO", "DEBUG", "WARNING", "ERROR")
_READ_TTL_S = 300
_JOBS_TTL_S = 30

# Session-state keys of the sidebar's connection controls.
CONFIG_KEY = "target.config"
DB_URI_KEY = "target.db_uri"
LOG_LEVEL_KEY = "target.log_level"


# --- target ----------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    """What the sidebar points at: a config file, a db_uri override, a log level."""

    config: str = ""
    db_uri: str = ""
    log_level: str = "INFO"

    @property
    def key(self) -> tuple[str, str, float]:
        """Cache key for everything read from this database.

        The config file's mtime is part of it, so editing ``config.yaml``
        (credentials, ``db_uri``, ``table_prefix``) is picked up on the next
        render without restarting the server.
        """
        path = Path(self.config or "config.yaml")
        try:
            stamp = path.stat().st_mtime
        except OSError:
            stamp = 0.0
        return (self.config, self.db_uri, stamp)


def target() -> Target:
    state = st.session_state
    return Target(
        config=str(state.get(CONFIG_KEY) or "").strip(),
        db_uri=str(state.get(DB_URI_KEY) or "").strip(),
        log_level=str(state.get(LOG_LEVEL_KEY) or "INFO"),
    )


def _load(config: str, db_uri: str) -> Config:
    return load_config(Path(config) if config else None, db_uri_override=db_uri or None)


def config(t: Target | None = None) -> tuple[Config | None, str | None]:
    """``(config, None)`` for the sidebar's target, or ``(None, message)``.

    ``load_config`` rejects a target it cannot use (no config.yaml, missing
    credentials); the message belongs on the page, not in a stack trace.
    """
    t = t or target()
    try:
        return _load(t.config, t.db_uri), None
    except Exception as exc:  # noqa: BLE001 - shown on the page
        return None, f"{type(exc).__name__}: {exc}"


@st.cache_resource(show_spinner=False, max_entries=8)
def _connection(key: tuple[str, str, float]) -> Any:
    config_path, db_uri, _stamp = key
    return connect(_load(config_path, db_uri))


def conn(key: tuple[str, str, float]) -> Any:
    return _connection(key)


def error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


@st.cache_resource(show_spinner=False)
def registry() -> RunRegistry:
    """The server-wide run registry (one per Streamlit process)."""
    return RunRegistry()


def clear_reads() -> None:
    """Forget every cached read (not the connection)."""
    for fn in (
        list_tables,
        read_table,
        table_status,
        list_jobs,
        list_functions,
    ):
        fn.clear()


def reconnect() -> None:
    clear_reads()
    _connection.clear()


# --- tables ----------------------------------------------------------------


@st.cache_data(ttl=_READ_TTL_S, show_spinner="Listing tables…")
def list_tables(key: tuple[str, str, float]) -> tuple[list[str], list[str]]:
    """``(prefixed example tables, shared tables present)``."""
    cfg = _load(key[0], key[1])
    return example_tables(list(conn(key).table_names()), cfg)


@dataclass(frozen=True)
class TableRead:
    name: str
    columns: list[str]
    rows: list[dict[str, Any]]
    total: int
    schema: pa.Schema
    computed: dict[str, ComputedColumn]
    schema_text: str
    version: int | None = None
    n_versions: int | None = None
    where: str | None = None
    hidden: list[str] = field(default_factory=list)  # Blob columns not selected


@st.cache_data(ttl=_READ_TTL_S, show_spinner="Reading table…")
def read_table(
    key: tuple[str, str, float],
    name: str,
    where: str | None = None,
    limit: int = 100,
    columns: tuple[str, ...] | None = None,
) -> TableRead:
    """A sample of ``name``: up to ``limit`` rows matching ``where``.

    ``columns=None`` selects everything but Blob V2 payloads, which would pull
    whole videos for a preview.
    """
    where = (where or "").strip() or None
    table = conn(key).open_table(name)
    schema = table.schema
    computed = computed_columns(schema)
    wanted = list(columns) if columns else default_columns(schema)
    hidden = [c for c in schema.names if c not in wanted]
    total = table.count_rows(where) if where else table.count_rows()
    query = table.search()
    if where:
        query = query.where(where)
    rows = query.select(wanted).limit(limit).to_list() if wanted else []
    version = n_versions = None
    try:
        version = table.version
        n_versions = len(table.list_versions())
    except Exception:  # noqa: BLE001 - versions are decoration
        pass
    return TableRead(
        name=name,
        columns=wanted,
        rows=rows,
        total=total,
        schema=schema,
        computed=computed,
        schema_text="\n".join(schema_lines(schema, computed)),
        version=version,
        n_versions=n_versions,
        where=where,
        hidden=hidden,
    )


@dataclass(frozen=True)
class FillGroup:
    columns: list[str]
    source: str  # "function text_stats@3" / "sql length(text)"
    filled: int | None  # None: the count failed


@dataclass(frozen=True)
class TableStatus:
    name: str
    rows: int
    n_columns: int
    groups: list[FillGroup]
    version: int | None = None
    n_versions: int | None = None

    @property
    def n_computed(self) -> int:
        return sum(len(g.columns) for g in self.groups)


@st.cache_data(ttl=_READ_TTL_S, show_spinner=False)
def table_status(key: tuple[str, str, float], name: str) -> TableStatus:
    """Row count and how far each computed column (group) has been filled."""
    table = conn(key).open_table(name)
    schema = table.schema
    computed = computed_columns(schema)
    total = table.count_rows()
    groups = []
    for columns, cc in fill_groups(schema.names, computed):
        try:
            filled: int | None = total - table.count_rows(f"`{columns[0]}` IS NULL")
        except Exception:  # noqa: BLE001 - a backend quirk; show "?"
            filled = None
        groups.append(FillGroup(columns, cc.describe(), filled))
    version = n_versions = None
    try:
        version = table.version
        n_versions = len(table.list_versions())
    except Exception:  # noqa: BLE001 - versions are decoration
        pass
    return TableStatus(name, total, len(schema.names), groups, version, n_versions)


def similar_rows(
    key: tuple[str, str, float],
    name: str,
    vector_column: str,
    vector: list[float],
    columns: list[str],
    k: int = 5,
) -> list[dict[str, Any]]:
    """The ``k`` nearest rows to ``vector`` (the selected row comes back first)."""
    table = conn(key).open_table(name)
    return (
        table.search(vector, vector_column_name=vector_column)
        .select(columns)
        .limit(k + 1)
        .to_list()
    )


def deletable(key: tuple[str, str, float]) -> list[str]:
    """What Delete table may drop, read fresh (never cached: it gates a drop)."""
    cfg = _load(key[0], key[1])
    return deletable_tables(list(conn(key).table_names()), cfg)


def drop_table(key: tuple[str, str, float], name: str) -> None:
    conn(key).drop_table(name)
    clear_reads()


# --- jobs ------------------------------------------------------------------


@dataclass(frozen=True)
class JobRow:
    job_id: str
    status: str
    type: str
    table: str
    created_ms: int | None

    @property
    def created(self) -> str:
        return format_ms(self.created_ms)

    def age(self) -> str:
        return age(SimpleNamespace(created_at_millis=self.created_ms))


# Page size for ``list_jobs``: the server's listing is paginated, and on a busy
# shared cluster reading every page takes minutes.
_JOBS_PAGE = 100
JOB_LIMITS = (100, 200, 500, 1000)


@st.cache_data(ttl=_JOBS_TTL_S, show_spinner="Listing jobs…")
def list_jobs(key: tuple[str, str, float], limit: int = 100) -> list[JobRow]:
    """The newest ``limit`` jobs, in every state, newest first.

    The server lists newest first, so the first pages are the recent jobs and
    the listing stops after ``limit`` of them instead of paging through the
    database's whole history. They are sorted again in case a server does not.
    """
    listing = conn(key).list_jobs(page_limit=min(limit, _JOBS_PAGE))
    infos = sort_newest_first(list(itertools.islice(listing, limit)))
    return [
        JobRow(job_id(i), job_status(i), job_type(i), job_table(i), created_ms(i))
        for i in infos
    ]


@dataclass(frozen=True)
class JobView:
    job_id: str
    status: str
    target: str
    age: str
    progress: str
    detail: str

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES


def read_job(
    key: tuple[str, str, float], job_id_: str, table: str | None = None
) -> JobView:
    """One job's full record with its events. Never cached: it is followed."""
    job = conn(key).open_job(job_id_)
    status = job_status(job)
    events = fetch_events(job, limit=1000)
    return JobView(
        job_id=job_id_,
        status=status,
        target=job_target(job, table),
        age=age(job),
        progress=progress_summary(job, events),
        # No events_limit: the CLI truncates because a terminal dump is
        # expensive, but this pane scrolls — show the whole log.
        detail=format_detail(job, events, events_limit=None, table=table),
    )


def cancel_job(key: tuple[str, str, float], job_id_: str) -> bool:
    ok = bool(conn(key).cancel_job(job_id_))
    list_jobs.clear()
    return ok


# --- functions -------------------------------------------------------------


@dataclass(frozen=True)
class FunctionRow:
    name: str
    version: str
    namespace: str
    state: str
    image: str
    created: str
    source_digest: str | None
    metadata: list[dict[str, str]]
    signature: list[dict[str, str]]


@st.cache_data(ttl=_READ_TTL_S, show_spinner="Listing Functions…")
def list_functions(
    key: tuple[str, str, float], namespace: tuple[str, ...]
) -> list[FunctionRow]:
    """Every registered version in ``namespace``, grouped by name, newest first."""
    versions = sorted(
        newest_first(
            list(conn(key).list_functions(namespace_path=list(namespace) or None))
        ),
        key=function_name,
    )
    return [
        FunctionRow(
            name=function_name(fv),
            version=function_version(fv),
            namespace=function_namespace(fv),
            state=function_state(fv),
            image=function_image(fv),
            created=function_created(fv),
            source_digest=function_source_digest(fv),
            metadata=catalog.function_metadata(fv),
            signature=catalog.function_signature(fv),
        )
        for fv in versions
    ]


@st.cache_data(show_spinner="Packaging this repo's Functions…")
def local_functions(key: tuple[str, str, float]) -> dict[str, catalog.LocalFunction]:
    """This repo's Functions by catalog name, packaged with the target's config.

    Keyed by the target, whose config mtime changes when the config does; the
    source itself only changes with the code, which restarts the server.
    """
    config_path, db_uri, _stamp = key
    return catalog.local_functions(_load(config_path, db_uri))


def drop_function(
    key: tuple[str, str, float], name: str, version: str, namespace: tuple[str, ...]
) -> bool:
    ok = bool(
        conn(key).drop_function(
            name, version=version, namespace_path=list(namespace) or None
        )
    )
    list_functions.clear()
    return ok


# --- flash messages ----------------------------------------------------------

_FLASH_KEY = "app.flash"


def flash(message: str, kind: str = "success") -> None:
    """Queue a message for the top of the next render (survives ``st.rerun``)."""
    st.session_state.setdefault(_FLASH_KEY, []).append((kind, message, time.time()))


def pop_flashes() -> list[tuple[str, str]]:
    items = st.session_state.pop(_FLASH_KEY, [])
    return [(kind, message) for kind, message, _ in items]

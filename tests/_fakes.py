"""In-memory stand-ins for the remote LanceDB connection, tables, jobs, and catalog.

The real ``lancedb`` package is installed and used for everything that works
offline: ``lancedb.function`` packaging, ``col``, ``FunctionVersion``
binding/``rename``, ``RefreshColumnResult``, the exception types. Only the
network boundary is faked here, and the fakes record every call so tests can
assert on what a step asked the server to do.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pyarrow as pa
from lancedb.exceptions import JobCancelledError, JobFailedError, JobNotFoundError
from lancedb.functions import (
    FunctionApplication,
    FunctionImage,
    FunctionVersion,
    RefreshColumnResult,
)

from fe_examples.core.config import Config

CONFLICT_MESSAGE = (
    "schema evolution is not supported on a table with registered Function bindings"
)


def fake_config(**over: Any) -> Config:
    base = dict(
        lancedb_api_key="test-key",
        host_override="http://fake-host",
        db_uri="db://test",
        table_prefix="fe_examples_",
    )
    base.update(over)
    return Config(**base)


# --- jobs -------------------------------------------------------------------


@dataclass
class FakeFailure:
    phase: str | None = None
    message: str | None = None
    retryable: bool | None = None


@dataclass
class FakeJobInfo:
    job_id: str
    table: str
    job_type: str = "function_refresh"
    state: str = "running"
    created_at_millis: int = 0


class FakeJob:
    """A ``lancedb.job.Job`` look-alike.

    Data access is method-only, as in lancedb 0.43 (``id()``, ``state()``,
    ``result()``…): a caller that reads ``job.state`` gets a bound method here
    exactly as it would from the real handle.

    ``transitions`` lists the states successive ``refresh()``/``status()`` calls
    walk through (the last one sticks), so polling code can be driven to a
    terminal state. ``fail`` makes ``wait`` raise ``JobFailedError``.
    """

    def __init__(
        self,
        id: str | None = "job-1",
        *,
        state: str = "finished",
        job_type: str = "function_refresh",
        creation_ms: int = 1_700_000_000_000,
        spec: dict | None = None,
        result: Any = None,
        failure: FakeFailure | None = None,
        events_rows: list[dict] | None = None,
        transitions: list[str] | None = None,
        fail: bool = False,
        cancelled: bool = False,
        progress: list[dict] | None = None,
    ):
        self._id = id
        self._job_type = job_type
        self._creation_ms = creation_ms
        self._spec = spec
        self._result = result
        self._failure = failure
        self._events = events_rows or []
        self._transitions = list(transitions or [])
        self._state = self._transitions.pop(0) if self._transitions else state
        self._fail = fail or state == "failed"
        self._cancelled = cancelled or state == "cancelled"
        self.events_calls: list[dict] = []
        self.cancel_calls = 0
        self.wait_calls: list[timedelta | None] = []
        # Successive ``progress()`` snapshots (the last one sticks); None = no
        # ``progress`` support, like a job from an older SDK.
        self._progress = list(progress) if progress is not None else None
        if self._progress is None:
            self.progress = None  # type: ignore[assignment]

    def id(self) -> str | None:
        return self._id

    def job_id(self) -> str | None:
        return self._id

    def state(self) -> str:
        return self._state

    def job_type(self) -> str:
        return self._job_type

    def creation_ms(self) -> int:
        return self._creation_ms

    def spec(self) -> dict | None:
        return self._spec

    def result(self) -> Any:
        return self._result

    def failure(self) -> FakeFailure | None:
        return self._failure

    def refresh(self) -> None:
        if self._transitions:
            self._state = self._transitions.pop(0)

    def checkout_latest(self) -> None:
        self.refresh()

    def status(self) -> str:
        self.refresh()
        return self._state

    def wait(self, timeout: timedelta | None = None):
        self.wait_calls.append(timeout)
        while self._transitions:
            self.refresh()
        if self._cancelled or self._state == "cancelled":
            self._state = "cancelled"
            raise JobCancelledError(f"job {self._id} cancelled")
        if self._fail or self._state == "failed":
            self._state = "failed"
            message = (self._failure.message if self._failure else None) or "job failed"
            raise JobFailedError(message)
        self._state = "finished"
        return self._result

    def progress(self) -> dict | None:
        if not self._progress:
            return None
        return dict(
            self._progress.pop(0) if len(self._progress) > 1 else self._progress[0]
        )

    def cancel(self) -> None:
        self.cancel_calls += 1
        self._state = "cancelled"
        self._cancelled = True

    def events(
        self, *, limit: int | None = None, filter: str | None = None
    ) -> pa.Table:
        self.events_calls.append({"limit": limit, "filter": filter})
        rows = self._events
        if filter:
            m = re.match(r"\s*state\s*=\s*'([^']+)'\s*$", filter)
            if m:
                rows = [r for r in rows if str(r.get("state")) == m.group(1)]
        if limit is not None:
            rows = rows[:limit]
        return (
            pa.Table.from_pylist(rows)
            if rows
            else pa.table({"state": pa.array([], pa.string())})
        )


def refresh_result(
    assigned: int = 0,
    failed: int = 0,
    remaining: int = 0,
    source: int = 1,
    published: int | None = 2,
):
    return RefreshColumnResult(
        rows_assigned=assigned,
        rows_failed=failed,
        rows_remaining=remaining,
        source_version=source,
        published_version=published,
    )


# --- catalog ----------------------------------------------------------------


def function_version_from(
    udf_def: Any,
    version: str | None = None,
    namespace_path: tuple[str, ...] = (),
    secret_bindings: tuple[Any, ...] | None = None,
) -> FunctionVersion:
    """A real ``FunctionVersion`` for a packaged ``FunctionDefinition`` (what the server returns).

    0.41 shape: versions are monotonic integers, the environment is an OCI
    ``image`` rather than an ``artifact`` + ``runtime`` pair, and the packaged
    source digest only reaches the client if the server echoes it in
    ``metadata`` — which this fake does, so catalog reuse stays exercised.
    """
    rr = udf_def.registration_request
    digest = rr.artifact.digest
    return FunctionVersion(
        name=rr.name,
        namespace_path=tuple(namespace_path),
        object_id="fn_" + digest.split(":")[-1][:8],
        location="catalog://functions/" + rr.name,
        version=version or "1",
        image=FunctionImage(
            manifest_digest="sha256:" + "i" * 64,
            descriptor={"mediaType": "application/vnd.oci.image.manifest.v1+json"},
            source=True,
        ),
        signature=rr.signature,
        secret_bindings=rr.secret_bindings
        if secret_bindings is None
        else tuple(secret_bindings),
        created_at_millis=1767225600000,  # 2026-01-01T00:00:00Z
        metadata={"artifact_digest": digest},
        source_digest=digest,
        disabled=False,
    )


# --- tables -----------------------------------------------------------------

# A CREATE [MATERIALIZED] VIEW the fake turns into an ordinary table, the way
# the server does: a materialized view appears in ``table_names``.
_CREATE_VIEW = re.compile(
    r"^\s*CREATE\s+(?:MATERIALIZED\s+)?VIEW\s+(?P<name>`[^`]+`|\w+)", re.IGNORECASE
)

_NULL_FILTER = re.compile(r"^\s*`?(\w+)`?\s+IS\s+(NOT\s+)?NULL\s*$", re.IGNORECASE)


class FakeQuery:
    def __init__(
        self, table: FakeTable, vector: Any = None, vector_column: str | None = None
    ):
        self._table = table
        self._columns: list[str] | None = None
        self._where: str | None = None
        self._limit: int | None = None
        self._offset = 0
        self.vector = vector
        self.vector_column = vector_column

    def select(self, columns: list[str]) -> FakeQuery:
        self._columns = list(columns)
        return self

    def where(self, predicate: str, prefilter: bool = True) -> FakeQuery:
        self._where = predicate
        self._table.wheres.append(predicate)
        return self

    def limit(self, n: int) -> FakeQuery:
        self._limit = n
        return self

    def offset(self, n: int) -> FakeQuery:
        self._offset = n
        return self

    def to_list(self) -> list[dict]:
        rows = self._table.filter_rows(self._where)
        rows = rows[self._offset :]
        if self._limit is not None:
            rows = rows[: self._limit]
        if self._columns is not None:
            rows = [{c: r.get(c) for c in self._columns} for r in rows]
        return [dict(r) for r in rows]

    def to_arrow(self) -> pa.Table:
        return pa.Table.from_pylist(self.to_list())


class FakeTable:
    """Rows + schema, with ``add_columns``/``refresh_column_async`` recording."""

    def __init__(
        self,
        name: str = "t",
        rows: list[dict] | None = None,
        *,
        schema: pa.Schema | None = None,
        version: int = 1,
        refuses_after_binding: bool = False,
        refresh_result: RefreshColumnResult | None = None,
        refresh_job: FakeJob | None = None,
    ):
        self.name = name
        self.rows: list[dict] = [dict(r) for r in (rows or [])]
        self._schema = schema
        self.version = version
        # The schema freeze of servers before 1.17: once a Function column
        # exists, add_columns and drop_columns are refused. The current server
        # accepts both, so the default is off; clone-fallback tests turn it on.
        self.refuses_after_binding = refuses_after_binding
        self._refresh_result = refresh_result
        self._refresh_job = refresh_job
        self.added_columns: list[Any] = []
        self.computed_declared: list[dict[str, str]] = []
        self.refreshed: list[str] = []
        self.checkouts = 0
        self.counts: list[str | None] = []
        self.wheres: list[str] = []
        self.dropped_columns: list[list[str]] = []
        self.appended: list[Any] = []
        self.add_retries: list[int | None] = []  # each add's retries=
        self.refresh_options: list[dict[str, Any]] = []
        self.add_options: list[dict[str, Any]] = []
        self._function_fields: dict[str, str] = {}  # column -> function name@version
        self._binding_groups: list[list[str]] = []  # sibling columns per binding

    # schema ---------------------------------------------------------------
    @property
    def schema(self) -> pa.Schema:
        if self._schema is not None:
            return self._schema
        base = pa.Table.from_pylist(self.rows).schema if self.rows else pa.schema([])
        return base

    def _set_schema(self, schema: pa.Schema) -> None:
        self._schema = schema

    def _append_field(self, f: pa.Field) -> None:
        self._set_schema(self.schema.append(f))

    def has_function_column(self) -> bool:
        return bool(self._function_fields)

    # mutations ------------------------------------------------------------
    def add_columns(
        self,
        transforms: Any = None,
        *,
        computed: dict[str, str] | None = None,
        **options: Any,
    ):
        self.add_options.append(dict(options))
        if self.refuses_after_binding and self.has_function_column():
            raise ValueError(CONFLICT_MESSAGE)
        if transforms is not None and computed is not None:
            raise ValueError(
                "add_columns cannot take both transforms and computed columns"
            )
        if computed:
            self.computed_declared.append(dict(computed))
            for col, expr in computed.items():
                self._append_field(
                    pa.field(
                        col,
                        pa.float64(),
                        metadata={
                            b"computed_column": b"true",
                            b"computed_column.kind": b"sql",
                            b"computed_column.expression": expr.encode(),
                            b"computed_column.inputs": json.dumps(
                                sorted(
                                    set(re.findall(r"[A-Za-z_]\w*", expr))
                                    & set(self.schema.names)
                                )
                            ).encode(),
                        },
                    )
                )
                for r in self.rows:
                    r.setdefault(col, None)
            self.version += 1
            return {"version": self.version}
        self.added_columns.append(transforms)
        columns, ref = self._binding_columns(transforms)
        self._binding_groups.append(list(columns))
        for col in columns:
            self._append_field(
                pa.field(
                    col,
                    pa.string(),
                    metadata={
                        b"computed_column": b"true",
                        b"computed_column.kind": b"function",
                        b"computed_column.function.binding_id": b"b1",
                    },
                )
            )
            self._function_fields[col] = ref
            for r in self.rows:
                r.setdefault(col, None)
        self.version += 1
        return {"version": self.version}

    @staticmethod
    def _binding_columns(transforms: Any) -> tuple[list[str], str]:
        if isinstance(transforms, dict):
            if len(transforms) != 1:
                raise ValueError(
                    "one add_columns call declares exactly one Function binding"
                )
            ((name, app),) = transforms.items()
            return [name], _app_ref(app)
        if isinstance(transforms, FunctionApplication):
            fields = [f.name for f in (transforms.output.fields or ())]
            renames = transforms.columns or {}
            return [renames.get(f, f) for f in fields] or ["<scalar>"], _app_ref(
                transforms
            )
        raise TypeError(f"unsupported transforms {transforms!r}")

    def drop_columns(self, columns: Any):
        if self.refuses_after_binding and self.has_function_column():
            raise ValueError(CONFLICT_MESSAGE)
        self.dropped_columns.append(list(columns))

    def refresh_column_async(self, column: str, **options: Any) -> FakeJob:
        if column not in self.schema.names:
            raise ValueError(f"{column!r} is not a computed column")
        self.refreshed.append(column)
        self.refresh_options.append(dict(options))
        if self._refresh_job is not None:
            return self._refresh_job
        group = next((g for g in self._binding_groups if column in g), [column])
        filled = 0
        for r in self.rows:
            if r.get(column) is None:
                filled += 1
            for col in group:
                if r.get(col) is None:
                    r[col] = f"<{col}>"
        result = self._refresh_result or refresh_result(
            assigned=filled, source=self.version, published=self.version + 2
        )
        self.version += 2
        return FakeJob(
            f"job-{column}", state="finished", result=result, spec={"column": column}
        )

    def checkout_latest(self) -> None:
        self.checkouts += 1

    def list_versions(self) -> list[dict]:
        return [{"version": v} for v in range(1, self.version + 1)]

    def add(self, data: Any, *, retries: int | None = None) -> None:
        self.add_retries.append(retries)
        self.appended.append(data)
        if isinstance(data, (pa.RecordBatch, pa.Table)):
            self.rows.extend(data.to_pylist())
        elif isinstance(data, list):
            self.rows.extend(dict(r) for r in data)

    # reads ----------------------------------------------------------------
    def filter_rows(self, where: str | None) -> list[dict]:
        if not where:
            return list(self.rows)
        m = _NULL_FILTER.match(where)
        if m:
            col, negate = m.group(1), bool(m.group(2))
            return [r for r in self.rows if (r.get(col) is None) != negate]
        return list(self.rows)

    def count_rows(self, filter: str | None = None) -> int:
        self.counts.append(filter)
        return len(self.filter_rows(filter))

    def search(
        self, query: Any = None, vector_column_name: str | None = None, **_: Any
    ) -> FakeQuery:
        return FakeQuery(self, vector=query, vector_column=vector_column_name)


def _app_ref(app: Any) -> str:
    fn = getattr(app, "function", None)
    return f"{getattr(fn, 'name', '?')}@{getattr(fn, 'version', '?')}"


# --- connection -------------------------------------------------------------


class _FakeReader:
    """What ``execute_query`` returns: a reader the statement runs behind."""

    def __init__(self, conn: Any, query: str) -> None:
        self._conn, self._query = conn, query

    def read_all(self) -> pa.Table:
        if self._conn.sql_read_error is not None:
            error, self._conn.sql_read_error = self._conn.sql_read_error, None
            raise error
        self._conn.drained.append(self._query)
        return pa.table({})


class FakeConn:
    def __init__(
        self,
        tables: dict[str, FakeTable] | None = None,
        *,
        jobs: list[FakeJob] | None = None,
        functions: list[FunctionVersion] | None = None,
        job_tables: dict[str, str] | None = None,
        register_job: FakeJob | None = None,
        sql_error: Exception | None = None,
    ):
        self.tables: dict[str, FakeTable] = dict(tables or {})
        self.jobs: dict[str, FakeJob] = {j.id(): j for j in (jobs or []) if j.id()}
        self.functions: list[FunctionVersion] = list(functions or [])
        self.job_tables = dict(job_tables or {})
        self._register_job = register_job
        self.sql_error = sql_error
        self.dropped: list[str] = []
        self.created: list[str] = []
        self.registered: list[Any] = []
        self.registered_namespaces: list[list[str]] = []
        self.registered_secrets: list[list[Any]] = []
        # (namespace path, name) -> value. Only the fake can read a value back.
        self.secrets: dict[tuple[tuple[str, ...], str], str] = {}
        self.dropped_functions: list[tuple[str, str]] = []
        self.cancelled: list[str] = []
        self.queries: list[str] = []
        self.drained: list[str] = []  # queries whose result was read to the end
        self.sql_read_error: Exception | None = None  # raised while reading

    # tables
    def table_names(self, **_: Any) -> list[str]:
        return sorted(self.tables)

    def open_table(self, name: str) -> FakeTable:
        try:
            return self.tables[name]
        except KeyError as exc:
            raise ValueError(f"Table '{name}' was not found") from exc

    def create_table(self, name: str, data: Any = None, **_: Any) -> FakeTable:
        self.created.append(name)
        t = FakeTable(name)
        if data is not None:
            t.add(data)
        self.tables[name] = t
        return t

    def drop_table(self, name: str) -> None:
        self.dropped.append(name)
        self.tables.pop(name, None)

    # SQL (views, materialized views)
    def execute_query(self, query: str, **_: Any) -> Any:
        self.queries.append(query)
        if self.sql_error is not None:
            error, self.sql_error = self.sql_error, None
            raise error
        name = _CREATE_VIEW.match(query)
        if name:
            self.tables.setdefault(name.group("name").strip("`"), FakeTable("view"))
        return _FakeReader(self, query)

    # secrets
    def create_secret(
        self, name: str, value: str, *, namespace_path: list[str] | None = None
    ) -> None:
        key = (tuple(namespace_path or ()), name)
        if key in self.secrets:
            raise sql_job_error(f"Secret '{_joined(key)}' already exists")
        self.secrets[key] = value

    def alter_secret(
        self, name: str, value: str, *, namespace_path: list[str] | None = None
    ) -> None:
        key = (tuple(namespace_path or ()), name)
        if key not in self.secrets:
            raise sql_job_error(f"Secret '{_joined(key)}' does not exist")
        self.secrets[key] = value

    def describe_secret(
        self, name: str, *, namespace_path: list[str] | None = None
    ) -> Any:
        from lancedb.secrets import SecretInfo

        key = (tuple(namespace_path or ()), name)
        if key not in self.secrets:
            raise sql_job_error(f"Secret '{_joined(key)}' does not exist")
        return SecretInfo(name=name, created_at_millis=0, updated_at_millis=0)

    def list_secrets(self, *, namespace_path: list[str] | None = None, **_: Any):
        want = tuple(namespace_path or ())
        return sorted(name for ns, name in self.secrets if ns == want)

    # catalog
    def create_function_async(
        self,
        udf_def: Any,
        *,
        secrets: Any = None,
        namespace_path: list[str] | None = None,
    ) -> FakeJob:
        """Register like the server: Secrets must exist, versions are content-addressed.

        The same source with the same Secret bindings is the same version; any
        other content under an existing name gets the next integer version.
        """
        self.registered.append(udf_def)
        self.registered_namespaces.append(list(namespace_path or []))
        self.registered_secrets.append(list(secrets or []))
        bindings = tuple(udf_def.bind_secrets(secrets).secret_bindings)
        for binding in bindings:
            key = (
                tuple(binding.secret_ref.namespace_path),
                binding.secret_ref.name,
            )
            if key not in self.secrets:
                raise http_error(
                    404,
                    f"Secret '{_joined(key)}' bound to {binding.variable} does not exist",
                )
        ns = tuple(namespace_path or ())
        digest = udf_def.registration_request.artifact.digest
        same_name = [
            f
            for f in self.functions
            if f.name == udf_def.registration_request.name
            and tuple(f.namespace_path) == ns
        ]
        fv = next(
            (
                f
                for f in same_name
                if (f.metadata or {}).get("artifact_digest") == digest
                and tuple(f.secret_bindings) == bindings
            ),
            None,
        )
        if fv is None:
            latest = max(
                (int(f.version) for f in same_name if str(f.version).isdigit()),
                default=0,
            )
            fv = function_version_from(
                udf_def,
                version=str(latest + 1),
                namespace_path=ns,
                secret_bindings=bindings,
            )
            self.functions.append(fv)
        if self._register_job is not None:
            return self._register_job
        return FakeJob(
            "job-register", state="finished", job_type="create_function", result=fv
        )

    def create_function(self, udf_def: Any, **kwargs: Any) -> FunctionVersion:
        return self.create_function_async(udf_def, **kwargs).wait()

    def get_function(
        self, name: str, *, version: str, namespace_path: list[str] | None = None
    ) -> FunctionVersion:
        want = tuple(namespace_path or ())
        for f in self.functions:
            if (
                f.name == name
                and f.version == version
                and tuple(f.namespace_path) == want
            ):
                return f
        raise ValueError(f"function {name}@{version} not found")

    def list_functions(
        self,
        *,
        namespace_path: list[str] | None = None,
        page_token: str | None = None,
        page_limit: int | None = None,
    ) -> list[FunctionVersion]:
        want = tuple(namespace_path or ())
        return sorted(
            (f for f in self.functions if tuple(f.namespace_path) == want),
            key=lambda f: (f.name, f.version),
        )

    def drop_function(
        self, name: str, *, version: str, namespace_path: list[str] | None = None
    ) -> bool:
        want = tuple(namespace_path or ())
        before = len(self.functions)
        self.functions = [
            f
            for f in self.functions
            if not (
                f.name == name
                and f.version == version
                and tuple(f.namespace_path) == want
            )
        ]
        self.dropped_functions.append((name, version))
        return len(self.functions) != before

    # jobs
    def list_jobs(self, **_: Any) -> list[FakeJobInfo]:
        return [
            FakeJobInfo(
                job_id=j.id() or "-",
                table=self.job_tables.get(j.id() or "", "-"),
                job_type=j.job_type(),
                state=j.state(),
                created_at_millis=j.creation_ms(),
            )
            for j in self.jobs.values()
        ]

    def open_job(self, job_id: str) -> FakeJob:
        try:
            return self.jobs[job_id]
        except KeyError as exc:
            raise JobNotFoundError(f"job {job_id} not found") from exc

    def cancel_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        job.cancel()
        self.cancelled.append(job_id)
        return True


def entry_with_runtime(
    udf_def: Any, *, runtime: Any = None, secrets: Any = None, version: str = "1"
) -> Any:
    """A catalog entry that reports its runtime identity (lancedb 0.42.0b12+).

    The only shape ``find_registered`` can match: source digest, runtime digest,
    signature, execution controls and Secret bindings all comparable. No version
    on the demos cluster reports a runtime digest yet (2026-11-20).
    ``runtime`` defaults to the definition's own.
    """
    from types import SimpleNamespace

    rr = udf_def.registration_request
    runtime = rr.runtime if runtime is None else runtime
    return SimpleNamespace(
        name=rr.name,
        version=version,
        namespace_path=(),
        source_digest=rr.artifact.digest,
        runtime=runtime,
        runtime_digest=runtime.digest,
        signature=rr.signature,
        batch_size=rr.batch_size,
        max_concurrency=rr.max_concurrency,
        row_timeout_seconds=rr.row_timeout_seconds,
        secret_bindings=tuple(udf_def.bind_secrets(secrets).secret_bindings)
        if secrets
        else (),
    )


def http_error(status: int, message: str) -> Exception:
    """A real ``HttpError`` worded like the cluster's (seen 2026-10-29)."""
    from lancedb.remote.errors import HttpError

    reason = {404: "Not Found", 409: "Conflict"}.get(status, "Error")
    body = json.dumps({"code": 4, "error": message})
    return HttpError(
        f"Http error: (request_id=req-fake) {status} {reason}: {body}",
        "req-fake",
        status,
    )


def sql_job_error(message: str) -> Exception:
    """A Secret call's failure as the cluster reports it (lancedb 0.42, seen 2026-11-04).

    Secret calls run as SQL jobs there, so they fail as ``JobFailedError`` with
    the reason only in the message, not as a typed ``HttpError``.
    """
    return JobFailedError(
        "Job failed: Runtime error: SQL error (request_id=req-fake): code: "
        f"'Internal error', message: \"Error executing SQL: Execution error: {message}\""
    )


def _joined(key: tuple[tuple[str, ...], str]) -> str:
    """How the server names a namespaced Secret in its messages."""
    path, name = key
    return "$".join([*path, name])


def patch_backend(
    monkeypatch: Any, module: Any, conn: FakeConn, cfg: Config | None = None
) -> Config:
    """Point ``module.connect``/``module.load_config`` at the fakes (for step + CLI tests)."""
    cfg = cfg or fake_config()
    if hasattr(module, "connect"):
        monkeypatch.setattr(module, "connect", lambda _cfg: conn)
    if hasattr(module, "load_config"):
        monkeypatch.setattr(module, "load_config", lambda *a, **k: cfg)
    return cfg


def fake_function_version(
    name: str = "text_stats",
    version: str = "1",
    *,
    # The example namespace, matching what `cfg.namespace_path` resolves to:
    # the server allows no dots in a name, so the prefix lives here.
    namespace_path: tuple[str, ...] = ("fe_examples",),
    inputs: tuple[tuple[str, str], ...] = (("text", "utf8"),),
    output_type: str = "int64",
    fields: tuple[tuple[str, str], ...] = (),
    initialization: tuple[tuple[str, str], ...] = (),
    created_at_millis: int = 1767225600000,  # 2026-01-01T00:00:00Z
    metadata: dict[str, str] | None = None,
    disabled: bool = False,
) -> FunctionVersion:
    """A real 0.41 ``FunctionVersion`` built by hand (no packaged UDF needed).

    ``fields`` makes the output a struct with those ``(name, arrow_type)``
    members; otherwise the output is the scalar ``output_type``. There is no
    runtime: 0.41 bakes the environment into the OCI image, so the catalog
    reports a manifest digest instead of packages, python version and a GPU
    marker.
    """
    from lancedb.functions import (
        FunctionOutput,
        FunctionParameter,
        FunctionResultField,
        FunctionSignature,
    )

    output = (
        FunctionOutput(
            kind="struct",
            arrow_type=None,
            nullable=False,
            fields=tuple(
                FunctionResultField(name=n, arrow_type=t, nullable=False)
                for n, t in fields
            ),
        )
        if fields
        else FunctionOutput(kind="scalar", arrow_type=output_type, nullable=False)
    )
    return FunctionVersion(
        name=name,
        namespace_path=namespace_path,
        object_id="fn_" + name.rsplit(".", 1)[-1],
        location="catalog://functions/" + name,
        version=version,
        image=FunctionImage(
            manifest_digest="sha256:" + "i" * 64,
            descriptor={"mediaType": "application/vnd.oci.image.manifest.v1+json"},
            source=True,
        ),
        signature=FunctionSignature(
            inputs=tuple(
                FunctionParameter(name=n, arrow_type=t, nullable=True)
                for n, t in inputs
            ),
            output=output,
            initialization=tuple(
                FunctionParameter(name=n, arrow_type=t, nullable=False)
                for n, t in initialization
            ),
        ),
        created_at_millis=created_at_millis,
        metadata=dict(metadata or {}),
        disabled=disabled,
    )

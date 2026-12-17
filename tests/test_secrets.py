"""Secrets: storing, checking, and carrying them through registration."""

from __future__ import annotations

import logging
from datetime import timedelta

import pytest

from fe_examples.core.functions import ensure_function, find_registered
from fe_examples.core.refresh import add_function_column
from fe_examples.core.secrets import (
    OPENAI_ENV_VAR,
    OPENAI_SECRET,
    MissingSecretError,
    ensure_secret,
    openai_secret,
    require_secret,
    secret_exists,
    secret_label,
)
from fe_examples.examples.openai_api.probe import build_openai_probe_udf
from tests._fakes import (
    FakeConn,
    FakeTable,
    entry_with_runtime,
    fake_config,
    http_error,
)

T = timedelta(minutes=1)
NS = ["fe_examples"]
VALUE = "sk-test-value-never-logged"


def test_ensure_secret_creates_then_rotates() -> None:
    conn = FakeConn()
    assert ensure_secret(conn, "k", VALUE, namespace_path=NS) == "created"
    assert ensure_secret(conn, "k", "sk-new", namespace_path=NS) == "rotated"
    assert conn.secrets[(("fe_examples",), "k")] == "sk-new"
    with pytest.raises(ValueError, match="empty"):
        ensure_secret(conn, "k", "", namespace_path=NS)


def test_ensure_secret_reraises_anything_but_a_conflict() -> None:
    class Refusing(FakeConn):
        def create_secret(self, *a, **k):
            raise http_error(403, "Forbidden: cannot write Secrets")

    with pytest.raises(Exception, match="403"):
        ensure_secret(Refusing(), "k", VALUE)


def test_secret_exists_on_the_sql_job_path() -> None:
    """The demos cluster answers Secret calls as SQL jobs (FakeConn mirrors it)."""
    conn = FakeConn()
    assert secret_exists(conn, "k", namespace_path=NS) is False
    ensure_secret(conn, "k", VALUE, namespace_path=NS)
    assert secret_exists(conn, "k", namespace_path=NS) is True

    class Down(FakeConn):
        def describe_secret(self, *a, **k):
            raise http_error(503, "Service Unavailable")

    with pytest.raises(Exception, match="503"):
        secret_exists(Down(), "k")


def _raising(method: str, exc: Exception) -> FakeConn:
    conn = FakeConn()

    def boom(*_a, **_k):
        raise exc

    setattr(conn, method, boom)
    return conn


def test_secret_exists_reads_the_typed_not_found() -> None:
    from lancedb.remote.errors import HttpError, SecretNotFoundError

    missing = HttpError(
        "404 Not Found", "req", 404, error_code="not_found", resource_kind="secret"
    )
    assert isinstance(missing, SecretNotFoundError)
    assert secret_exists(_raising("describe_secret", missing), "k") is False


def test_a_route_not_found_is_not_a_missing_secret() -> None:
    """A client/server API mismatch must surface, not read as "run setup"."""
    route = http_error(404, "Route not found: POST /v1/secret/fe_examples$k/describe")
    with pytest.raises(Exception, match="Route not found"):
        secret_exists(_raising("describe_secret", route), "k")
    with pytest.raises(Exception, match="Route not found"):
        ensure_secret(_raising("create_secret", route), "k", VALUE)


def test_ensure_secret_rotates_on_a_typed_conflict() -> None:
    from lancedb.remote.errors import HttpError

    conn = FakeConn()
    conn.secrets[((), "k")] = "old"
    taken = HttpError(
        "409 Conflict", "req", 409, error_code="already_exists", resource_kind="secret"
    )
    conn.create_secret = lambda *_a, **_k: (_ for _ in ()).throw(taken)
    assert ensure_secret(conn, "k", VALUE) == "rotated"
    assert conn.secrets[((), "k")] == VALUE


def test_require_secret_names_the_secret_and_the_remedy(cfg) -> None:
    binding = openai_secret(cfg)
    with pytest.raises(MissingSecretError) as excinfo:
        require_secret(FakeConn(), binding, hint="run openai-setup")
    assert "fe_examples/openai_api_key does not exist; run openai-setup" in str(
        excinfo.value
    )
    conn = FakeConn()
    ensure_secret(conn, OPENAI_SECRET, VALUE, namespace_path=NS)
    require_secret(conn, binding, hint="unused")


def test_openai_secret_binding_follows_the_namespace() -> None:
    binding = openai_secret(fake_config())
    assert binding.secret_name == OPENAI_SECRET
    assert binding.env_variable == OPENAI_ENV_VAR
    assert binding.secret_namespace_path == ["fe_examples"]
    assert openai_secret(fake_config(table_prefix="")).secret_namespace_path == []
    assert secret_label("k", ["a", "b"]) == "a/b/k" and secret_label("k") == "k"


def _conn_with_key(cfg) -> FakeConn:
    conn = FakeConn()
    ensure_secret(conn, OPENAI_SECRET, VALUE, namespace_path=cfg.namespace_path)
    return conn


def test_registration_carries_the_binding_and_never_the_value(cfg, caplog) -> None:
    conn = _conn_with_key(cfg)
    caplog.set_level(logging.INFO, logger="fe_examples")
    fv = ensure_function(
        conn,
        build_openai_probe_udf(cfg),
        timeout=T,
        namespace_path=cfg.namespace_path,
        secrets=[openai_secret(cfg)],
    )
    assert conn.registered_secrets == [[openai_secret(cfg)]]
    (binding,) = fv.secret_bindings
    assert binding.variable == OPENAI_ENV_VAR
    assert binding.secret_ref.name == OPENAI_SECRET
    assert "OPENAI_API_KEY <- fe_examples/openai_api_key" in caplog.text
    assert VALUE not in caplog.text


def test_a_version_without_the_secret_is_not_reused(cfg) -> None:
    """Same source, no binding: same digest, but no key on the worker."""
    conn = _conn_with_key(cfg)
    udf_def = build_openai_probe_udf(cfg)
    secrets = [openai_secret(cfg)]
    bare = entry_with_runtime(udf_def, version="1")
    conn.list_functions = lambda **_: [bare]
    assert find_registered(conn, udf_def, namespace_path=NS, secrets=secrets) is None
    bound = entry_with_runtime(udf_def, secrets=secrets, version="2")
    conn.list_functions = lambda **_: [bare, bound]
    found = find_registered(conn, udf_def, namespace_path=NS, secrets=secrets)
    assert found is bound
    # ... and the bound version is not mistaken for the bare one either.
    assert find_registered(conn, udf_def, namespace_path=NS) is bare


def test_registration_with_and_without_the_secret_are_two_versions(cfg) -> None:
    conn = _conn_with_key(cfg)
    udf_def = build_openai_probe_udf(cfg)
    bare = ensure_function(conn, udf_def, timeout=T, namespace_path=NS)
    bound = ensure_function(
        conn, udf_def, timeout=T, namespace_path=NS, secrets=[openai_secret(cfg)]
    )
    assert bare.secret_bindings == () and bound.secret_bindings
    assert bound.version != bare.version


def test_registration_fails_when_the_secret_is_missing(cfg) -> None:
    with pytest.raises(Exception, match="404"):
        ensure_function(
            FakeConn(),
            build_openai_probe_udf(cfg),
            timeout=T,
            namespace_path=NS,
            secrets=[openai_secret(cfg)],
        )


def test_clone_fallback_keeps_the_secret(cfg) -> None:
    conn = _conn_with_key(cfg)
    table = FakeTable(
        "fe_examples_probe", [{"id": 1, "models": "m"}], refuses_after_binding=True
    )
    conn.tables[table.name] = table
    table._function_fields["other"] = "x@1"  # already bound: refuses a second
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_openai_probe_udf(cfg),
        inputs={"models": "models"},
        output={"reachable": "reachable", "status": "status"},
        secrets=[openai_secret(cfg)],
        on_conflict="clone",
    )
    assert out.cloned_from == table.name
    assert out.function.secret_bindings
    assert all(s == [openai_secret(cfg)] for s in conn.registered_secrets)


def test_a_409_inside_a_request_id_is_not_a_conflict() -> None:
    """Only the reason counts: request IDs are hex and often contain "409"."""
    from lancedb.exceptions import JobFailedError

    from fe_examples.core.common import _already_exists

    integrity = JobFailedError(
        "Job failed: SQL error (request_id=4f2409a1-77): Secret store integrity error"
    )
    assert not _already_exists(integrity)
    with pytest.raises(JobFailedError, match="integrity"):
        ensure_secret(_raising("create_secret", integrity), "k", VALUE)
    commit = JobFailedError("Job failed: commit conflict, retry the write")
    with pytest.raises(JobFailedError, match="commit conflict"):
        ensure_secret(_raising("create_secret", commit), "k", VALUE)

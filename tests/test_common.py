"""Tests for the connection helpers in ``fe_examples/core/common.py``."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from fe_examples.core import common
from tests._fakes import fake_config


class FakeCatalog:
    def __init__(self, error: Exception | None = None):
        self.created: list[tuple[str, bool]] = []
        self.error = error

    def create_database(self, name: str, *, exist_ok: bool = False) -> Any:
        if self.error is not None:
            raise self.error
        self.created.append((name, exist_ok))
        return object()


def _patch_lancedb(
    monkeypatch: pytest.MonkeyPatch, catalog: FakeCatalog
) -> dict[str, Any]:
    """Stand in for the two lancedb entry points ``connect`` reaches for."""
    import lancedb

    seen: dict[str, Any] = {}

    def fake_connect_catalog(endpoint, **kwargs):
        seen["catalog_endpoint"] = endpoint
        seen["catalog_kwargs"] = kwargs
        return catalog

    def fake_connect(uri, **kwargs):
        seen["connect_uri"] = uri
        seen["connect_kwargs"] = kwargs
        return "connection"

    monkeypatch.setattr(lancedb, "connect_catalog", fake_connect_catalog)
    monkeypatch.setattr(lancedb, "connect", fake_connect)
    return seen


def test_ensure_database_creates_idempotently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = FakeCatalog()
    seen = _patch_lancedb(monkeypatch, catalog)
    cfg = fake_config()

    assert common.ensure_database(cfg) is True
    # exist_ok keeps this a no-op when the database is already there.
    assert catalog.created == [(cfg.database_name, True)]
    assert seen["catalog_endpoint"] == cfg.host_override
    assert seen["catalog_kwargs"] == {"api_key": cfg.lancedb_api_key}


def test_ensure_database_swallows_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    # A catalog that refuses must not stop the caller getting a connection: the
    # eventual "database not found" is a clearer error than anything here.
    catalog = FakeCatalog(error=RuntimeError("catalog down"))
    _patch_lancedb(monkeypatch, catalog)
    assert common.ensure_database(fake_config()) is False


def test_connect_ensures_the_database_then_connects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = FakeCatalog()
    seen = _patch_lancedb(monkeypatch, catalog)
    cfg = fake_config()

    assert common.connect(cfg) == "connection"
    assert catalog.created == [(cfg.database_name, True)]
    assert seen["connect_uri"] == cfg.db_uri
    assert seen["connect_kwargs"] == {
        "api_key": cfg.lancedb_api_key,
        "region": cfg.lancedb_region,
        "host_override": cfg.host_override,
    }


def test_connect_skips_the_create_when_turned_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = FakeCatalog()
    seen = _patch_lancedb(monkeypatch, catalog)
    cfg = replace(fake_config(), create_database_if_missing=False)

    assert common.connect(cfg) == "connection"
    assert catalog.created == []  # no catalog round trip at all
    assert "catalog_endpoint" not in seen
    assert seen["connect_uri"] == cfg.db_uri


class FakeNamespaceConn:
    def __init__(self, error: Exception | None = None):
        self.namespaces: list[tuple[tuple[str, ...], str | None]] = []
        self.error = error

    def create_namespace(self, namespace_path, mode=None, properties=None):
        if self.error is not None:
            raise self.error
        self.namespaces.append((tuple(namespace_path), mode))
        return object()


def test_ensure_namespace_creates_idempotently() -> None:
    conn = FakeNamespaceConn()
    cfg = fake_config()
    assert common.ensure_namespace(conn, cfg) is True
    assert conn.namespaces == [(("fe_examples",), "exist_ok")]


def test_ensure_namespace_skips_the_root() -> None:
    # The root namespace always exists; creating it would be meaningless.
    conn = FakeNamespaceConn()
    cfg = replace(fake_config(), table_prefix="")
    assert cfg.namespace_path == []
    assert common.ensure_namespace(conn, cfg) is True
    assert conn.namespaces == []


def test_ensure_namespace_treats_a_conflict_as_success() -> None:
    # This server answers 409 for an existing namespace whatever the mode, so
    # "exist_ok" cannot be relied on; the postcondition still holds.
    from lancedb.remote.errors import HttpError

    for error in (
        RuntimeError("409 Conflict: Namespace already exists"),
        RuntimeError("namespace already exists"),
        HttpError("Conflict: name taken", "req", 409),
    ):
        conn = FakeNamespaceConn(error=error)
        assert common.ensure_namespace(conn, fake_config()) is True


def test_a_commit_conflict_is_not_an_existing_namespace() -> None:
    """Only a taken name counts; "conflict" alone can be a real failure."""
    conn = FakeNamespaceConn(error=RuntimeError("commit conflict, retry the write"))
    assert common.ensure_namespace(conn, fake_config()) is False


def test_ensure_namespace_swallows_failures() -> None:
    conn = FakeNamespaceConn(error=RuntimeError("catalog down"))
    assert common.ensure_namespace(conn, fake_config()) is False


def test_connect_ensures_database_then_namespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = FakeCatalog()
    namespace_conn = FakeNamespaceConn()
    import lancedb

    monkeypatch.setattr(lancedb, "connect_catalog", lambda endpoint, **kw: catalog)
    monkeypatch.setattr(lancedb, "connect", lambda uri, **kw: namespace_conn)
    cfg = fake_config()

    assert common.connect(cfg) is namespace_conn
    # The database is a catalog-level create; the namespace goes through the
    # connection, so it can only happen after connecting.
    assert catalog.created == [(cfg.database_name, True)]
    assert namespace_conn.namespaces == [(("fe_examples",), "exist_ok")]


def test_connect_skips_both_when_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = FakeCatalog()
    namespace_conn = FakeNamespaceConn()
    import lancedb

    monkeypatch.setattr(lancedb, "connect_catalog", lambda endpoint, **kw: catalog)
    monkeypatch.setattr(lancedb, "connect", lambda uri, **kw: namespace_conn)
    cfg = replace(fake_config(), create_database_if_missing=False)

    assert common.connect(cfg) is namespace_conn
    assert catalog.created == []
    assert namespace_conn.namespaces == []

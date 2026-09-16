"""Smoke tests shared by every ops CLI: the connection controls reach ``load_config``."""

from __future__ import annotations

import importlib
import logging

import pytest
from typer.testing import CliRunner

from fe_examples.ops import _common
from tests._fakes import FakeConn, FakeTable, fake_config


@pytest.mark.parametrize(
    ("module_name", "argv"),
    [
        ("jobs", []),
        ("jobs", ["describe", "j1"]),
        ("jobs", ["events", "j1"]),
        ("jobs", ["tail", "j1", "--once"]),
        ("functions", []),
        ("functions", ["describe", "fe_examples.f"]),
        ("stats", []),
        ("cleanup", ["--yes"]),
        ("delete_table", ["fe_examples_t", "--yes"]),
    ],
)
def test_ops_cli_forwards_db_uri_override_to_load_config(
    module_name: str, argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--db-uri`` must reach ``load_config(db_uri_override=...)``, not be
    assigned onto the Config afterwards (which would skip ``normalize_db_uri``)."""
    from tests._fakes import FakeJob, fake_function_version

    module = importlib.import_module(f"fe_examples.ops.{module_name}")
    captured: dict = {}

    def _fake_load_config(_config=None, **kwargs):
        captured.update(kwargs)
        return fake_config(db_uri="db://scratch")

    conn = FakeConn(
        {"fe_examples_t": FakeTable(rows=[{"a": 1}])},
        jobs=[FakeJob("j1", state="finished")],
        functions=[fake_function_version("fe_examples.f")],
    )
    monkeypatch.setattr(_common, "load_config", _fake_load_config)
    monkeypatch.setattr(_common, "connect", lambda _cfg: conn)

    result = CliRunner().invoke(
        module.app, [*argv, "--db-uri", "scratch", "--log-level", "ERROR"]
    )

    assert result.exit_code == 0, result.output
    assert captured.get("db_uri_override") == "scratch"


def test_open_connection_sets_up_logging_and_connects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict = {}
    cfg = fake_config()
    monkeypatch.setattr(_common, "load_config", lambda p, **kw: seen.update(kw) or cfg)
    monkeypatch.setattr(_common, "connect", lambda c: ("conn", c))
    monkeypatch.setattr(_common, "setup_logging", lambda lvl: seen.update(level=lvl))

    got_cfg, conn = _common.open_connection(None, "db://x", "DEBUG")
    assert got_cfg is cfg
    assert conn == ("conn", cfg)
    assert seen == {"db_uri_override": "db://x", "level": "DEBUG"}
    logging.getLogger("fe_examples").setLevel(logging.WARNING)

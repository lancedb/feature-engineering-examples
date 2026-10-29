"""Tests for the ``cleanup`` CLI: only example tables (and prefixed Functions) go."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from fe_examples.ops import _common, cleanup
from tests._fakes import (
    FakeConn,
    FakeTable,
    fake_config,
    fake_function_version,
    patch_backend,
)

runner = CliRunner()


def _conn() -> FakeConn:
    return FakeConn(
        {
            "fe_examples_images": FakeTable(),
            "fe_examples_pdfs": FakeTable(),
            "fineweb_edu": FakeTable(),
            "unrelated": FakeTable(),
        },
        functions=[
            fake_function_version("text_stats", "1"),
            fake_function_version("text_stats", "2"),
            # Another team's Function, in its own namespace: cleanup must
            # not reach into it.
            fake_function_version("udf", "1", namespace_path=("someone_else",)),
        ],
    )


def test_cleanup_drops_only_prefixed_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = _conn()
    patch_backend(monkeypatch, _common, conn)
    result = runner.invoke(cleanup.app, ["--yes"])
    assert result.exit_code == 0, result.output
    assert "About to drop from db://test (table prefix 'fe_examples_')" in result.output
    assert conn.dropped == ["fe_examples_images", "fe_examples_pdfs"]
    assert "dropped fe_examples_images" in result.output
    assert conn.dropped_functions == []  # --functions not passed
    assert (
        "functions"
        not in result.output.lower().split("about to drop")[1].split("dropped")[0]
    )


def test_cleanup_confirms_and_declining_drops_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _conn()
    patch_backend(monkeypatch, _common, conn)
    result = runner.invoke(cleanup.app, [], input="n\n")
    assert result.exit_code != 0
    assert conn.dropped == []

    result = runner.invoke(cleanup.app, [], input="y\n")
    assert result.exit_code == 0, result.output
    assert "Proceed?" in result.output
    assert conn.dropped == ["fe_examples_images", "fe_examples_pdfs"]


def test_cleanup_dry_run_lists_without_dropping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _conn()
    patch_backend(monkeypatch, _common, conn)
    result = runner.invoke(cleanup.app, ["--dry-run", "--functions"])
    assert result.exit_code == 0, result.output
    assert "- fe_examples_images" in result.output
    assert "- text_stats@1" in result.output
    assert "someone_else" not in result.output
    assert "dry run" in result.output
    assert conn.dropped == [] and conn.dropped_functions == []


def test_cleanup_functions_uses_the_function_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _conn()
    patch_backend(monkeypatch, _common, conn)
    result = runner.invoke(cleanup.app, ["--yes", "--functions"])
    assert result.exit_code == 0, result.output
    assert "functions (namespace fe_examples)" in result.output
    assert conn.dropped_functions == [
        ("text_stats", "1"),
        ("text_stats", "2"),
    ]
    assert [(f.name, tuple(f.namespace_path)) for f in conn.functions] == [
        ("udf", ("someone_else",))
    ]

    conn = _conn()
    patch_backend(monkeypatch, _common, conn)
    result = runner.invoke(
        cleanup.app,
        ["--yes", "--functions", "--function-namespace", "someone_else"],
    )
    assert result.exit_code == 0, result.output
    assert conn.dropped_functions == [("udf", "1")]


def test_cleanup_never_targets_fineweb_edu_even_with_empty_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _conn()
    patch_backend(monkeypatch, _common, conn, fake_config(table_prefix=""))
    result = runner.invoke(cleanup.app, ["--yes"])
    assert result.exit_code == 0, result.output
    assert "fineweb_edu" not in conn.dropped
    assert sorted(conn.dropped) == [
        "fe_examples_images",
        "fe_examples_pdfs",
        "unrelated",
    ]
    assert "fineweb_edu" in conn.tables


def test_cleanup_nothing_to_do_and_per_item_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = FakeConn({"fineweb_edu": FakeTable()})
    patch_backend(monkeypatch, _common, conn)
    result = runner.invoke(cleanup.app, ["--yes", "--functions"])
    assert result.exit_code == 0, result.output
    assert "nothing to clean up" in result.output

    conn = _conn()
    patch_backend(monkeypatch, _common, conn)

    def _drop_table(name):
        raise RuntimeError(f"locked {name}")

    def _drop_function(name, *, version, namespace_path=None):
        return False

    monkeypatch.setattr(conn, "drop_table", _drop_table)
    monkeypatch.setattr(conn, "drop_function", _drop_function)
    result = runner.invoke(cleanup.app, ["--yes", "--functions"])
    assert result.exit_code == 0, result.output
    assert "skip fe_examples_images: locked fe_examples_images" in result.output
    assert "skip text_stats@1: not found" in result.output

    def _boom(name, *, version, namespace_path=None):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(conn, "drop_function", _boom)
    result = runner.invoke(cleanup.app, ["--yes", "--functions"])
    assert "skip text_stats@1: catalog down" in result.output

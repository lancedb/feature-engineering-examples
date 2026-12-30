"""Tests for the ``functions`` CLI and its pure formatters."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from fe_examples.ops import _common, functions
from tests._fakes import FakeConn, fake_function_version, patch_backend

runner = CliRunner()


def _conn() -> FakeConn:
    return FakeConn(
        functions=[
            fake_function_version(
                "text_stats",
                "1",
                created_at_millis=1767225600000,  # 2026-01-01
                fields=(("word_count", "int64"), ("avg_word_len", "double")),
            ),
            fake_function_version(
                "text_stats",
                "2",
                created_at_millis=1769904000000,  # 2026-02-01
                fields=(("word_count", "int64"),),
            ),
            fake_function_version(
                "minilm_embedding",
                "1",
                initialization=(("model_id", "utf8"),),
                metadata={"artifact_digest": "sha256:abc123"},
                output_type="fixed_size_list<float32>[384]",
            ),
            fake_function_version(
                "ffmpeg_version",
                "1",
                namespace_path=("media",),
                disabled=True,
            ),
        ]
    )


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> FakeConn:
    fake = _conn()
    patch_backend(monkeypatch, _common, fake)
    return fake


def test_format_function_row_and_detail_are_getattr_tolerant() -> None:
    row = functions.format_function_row(object())
    assert row.startswith("-")
    assert "active" in row  # a catalog entry is active unless it says otherwise
    detail = functions.format_function_detail(object())
    assert "name:      -" in detail
    assert "inputs:    (none)" in detail
    assert "image:" not in detail

    fv = fake_function_version(
        fields=(("x", "int64"),),
        initialization=(("model_id", "utf8"),),
        metadata={"artifact_digest": "sha256:abc123"},
    )
    row = functions.format_function_row(fv)
    assert "active" in row and "2026-01-01" in row
    detail = functions.format_function_detail(fv)
    assert "text: utf8 (nullable)" in detail
    assert "output:    struct" in detail and "    x: int64" in detail
    assert "image:     sha256:" in detail and "(source)" in detail
    assert "init:" in detail and "    model_id: utf8" in detail
    assert "    artifact_digest=sha256:abc123" in detail


def test_disabled_and_namespaced_versions_render() -> None:
    fv = fake_function_version("probe", "3", namespace_path=("media",), disabled=True)
    row = functions.format_function_row(fv)
    assert "media" in row and "disabled" in row
    detail = functions.format_function_detail(fv)
    assert "namespace: media" in detail
    assert "state:     disabled" in detail
    assert "version:   3" in detail


def test_describe_separates_fixed_values_from_binding_options(cfg) -> None:
    from fe_examples.examples._shared.minilm import build_minilm_udf
    from tests._fakes import function_version_from

    fv = function_version_from(build_minilm_udf(cfg, dim=512))
    detail = functions.format_function_detail(fv)
    assert "init:\n    model_id: utf8" in detail
    assert "fixed init:\n    dim: int64 (nullable) = 512" in detail


def test_listing(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, [])
    assert result.exit_code == 0, result.output
    assert "functions: 3" in result.output
    assert "NAME" in result.output and "NAMESPACE" in result.output
    # Names are bare now; the namespace is its own column.
    names = [
        line.split()[0]
        for line in result.output.splitlines()
        if line and line[0].isalpha() and not line.startswith(("NAME", "db_uri"))
    ]
    assert names == ["minilm_embedding", "text_stats", "text_stats"]


def test_listing_scopes_to_a_namespace(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, ["--namespace", "media"])
    assert result.exit_code == 0, result.output
    assert "namespace: media" in result.output
    assert "ffmpeg_version" in result.output and "disabled" in result.output
    assert "minilm_embedding" not in result.output

    # An explicit empty --namespace means the root, where nothing is registered.
    result = runner.invoke(functions.app, ["--namespace", ""])
    assert "namespace: (root)" in result.output
    assert "(no functions registered)" in result.output


def test_listing_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_backend(monkeypatch, _common, FakeConn())
    result = runner.invoke(functions.app, [])
    assert result.exit_code == 0, result.output
    assert "(no functions registered)" in result.output


def test_describe_defaults_to_newest(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, ["describe", "text_stats"])
    assert result.exit_code == 0, result.output
    assert "(2 versions; showing the newest)" in result.output
    assert "version:   2" in result.output
    assert "avg_word_len" not in result.output


def test_describe_explicit_version_and_missing(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, ["describe", "text_stats", "--version", "1"])
    assert result.exit_code == 0, result.output
    assert "version:   1" in result.output
    assert "avg_word_len: double" in result.output

    result = runner.invoke(functions.app, ["describe", "nope"])
    assert result.exit_code == 1
    assert "no function named nope" in result.output

    result = runner.invoke(functions.app, ["describe", "nope", "--version", "v"])
    assert result.exit_code == 1
    assert "nope@v not found" in result.output


def test_describe_shows_initialization_and_metadata(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, ["describe", "minilm_embedding"])
    assert result.exit_code == 0, result.output
    assert "init:" in result.output and "model_id: utf8" in result.output
    assert "artifact_digest=sha256:abc123" in result.output
    assert "output:    fixed_size_list<float32>[384]" in result.output

    # It lives in another namespace, so describe needs to be told.
    result = runner.invoke(
        functions.app, ["describe", "ffmpeg_version", "--namespace", "media"]
    )
    assert result.exit_code == 0, result.output
    assert "namespace: media" in result.output
    assert "state:     disabled" in result.output


def test_drop_single_version(conn: FakeConn) -> None:
    result = runner.invoke(
        functions.app,
        ["drop", "text_stats", "--version", "1", "--yes"],
    )
    assert result.exit_code == 0, result.output
    assert "dropped text_stats@1" in result.output
    assert conn.dropped_functions == [("text_stats", "1")]
    assert [f.version for f in conn.functions if f.name == "text_stats"] == ["2"]


def test_drop_all_versions_confirms(conn: FakeConn) -> None:
    result = runner.invoke(
        functions.app, ["drop", "text_stats", "--all-versions"], input="n\n"
    )
    assert result.exit_code != 0
    assert conn.dropped_functions == []

    result = runner.invoke(
        functions.app, ["drop", "text_stats", "--all-versions"], input="y\n"
    )
    assert result.exit_code == 0, result.output
    assert "- text_stats@2" in result.output
    assert "- text_stats@1" in result.output
    assert sorted(conn.dropped_functions) == [
        ("text_stats", "1"),
        ("text_stats", "2"),
    ]


def test_drop_argument_validation_and_failures(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, ["drop", "text_stats", "-y"])
    assert result.exit_code != 0
    assert conn.dropped_functions == []

    result = runner.invoke(
        functions.app,
        ["drop", "x", "--version", "v", "--all-versions", "-y"],
    )
    assert result.exit_code != 0

    result = runner.invoke(functions.app, ["drop", "nope", "--all-versions", "-y"])
    assert result.exit_code == 1
    assert "no function named nope" in result.output

    result = runner.invoke(functions.app, ["drop", "nope", "--version", "v", "-y"])
    assert result.exit_code == 1
    assert "not found: nope@v" in result.output


def test_drop_reports_exception(
    conn: FakeConn, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(name, *, version, namespace_path=None):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(conn, "drop_function", _boom)
    result = runner.invoke(functions.app, ["drop", "x", "--version", "v", "-y"])
    assert result.exit_code == 1
    assert "skip x@v: catalog down" in result.output

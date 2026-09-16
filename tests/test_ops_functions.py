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
                "fe_examples.text_stats",
                "fv_old",
                created_at="2026-01-01T00:00:00Z",
                fields=(("word_count", "int64"), ("avg_word_len", "double")),
            ),
            fake_function_version(
                "fe_examples.text_stats",
                "fv_new",
                created_at="2026-02-01T00:00:00Z",
                fields=(("word_count", "int64"),),
            ),
            fake_function_version(
                "fe_examples.minilm_embedding",
                "fv_emb",
                gpu=True,
                packages=("torch==2.4.0", "sentence-transformers", "numpy", "extra"),
                env={"HF_HOME": "/tmp/hf_cache"},
                output_type="fixed_size_list<float32>[384]",
            ),
            fake_function_version(
                "fe_examples.ffmpeg_version",
                "fv_ff",
                packages=("ffmpeg",),
                channels=("conda-forge",),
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
    assert "cpu" in row
    detail = functions.format_function_detail(object())
    assert "name:      -" in detail
    assert "inputs:    (none)" in detail
    assert "runtime:" not in detail

    fv = fake_function_version(
        gpu=True,
        packages=("a", "b", "c", "d"),
        env={"K": "v"},
        fields=(("x", "int64"),),
    )
    row = functions.format_function_row(fv)
    assert "gpu" in row and "a, b, c +1" in row
    detail = functions.format_function_detail(fv)
    assert "text: utf8 (nullable)" in detail
    assert "output:    struct" in detail and "    x: int64" in detail
    assert "gpu=True" in detail
    assert "    K=v" in detail
    assert "runtime_digest: sha256:rrrrrrrr" in detail


def test_listing(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, [])
    assert result.exit_code == 0, result.output
    assert "functions: 4" in result.output
    assert "NAME" in result.output and "PACKAGES" in result.output
    lines = [
        line for line in result.output.splitlines() if line.startswith("fe_examples.")
    ]
    assert [line.split()[0] for line in lines] == [
        "fe_examples.ffmpeg_version",
        "fe_examples.minilm_embedding",
        "fe_examples.text_stats",
        "fe_examples.text_stats",
    ]
    assert "torch==2.4.0, sentence-transformers, numpy +1" in result.output
    assert " gpu " in result.output


def test_listing_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_backend(monkeypatch, _common, FakeConn())
    result = runner.invoke(functions.app, [])
    assert result.exit_code == 0, result.output
    assert "(no functions registered)" in result.output


def test_describe_defaults_to_newest(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, ["describe", "fe_examples.text_stats"])
    assert result.exit_code == 0, result.output
    assert "(2 versions; showing the newest)" in result.output
    assert "version:   fv_new" in result.output
    assert "avg_word_len" not in result.output


def test_describe_explicit_version_and_missing(conn: FakeConn) -> None:
    result = runner.invoke(
        functions.app, ["describe", "fe_examples.text_stats", "--version", "fv_old"]
    )
    assert result.exit_code == 0, result.output
    assert "version:   fv_old" in result.output
    assert "avg_word_len: double" in result.output

    result = runner.invoke(functions.app, ["describe", "nope"])
    assert result.exit_code == 1
    assert "no function named nope" in result.output

    result = runner.invoke(functions.app, ["describe", "nope", "--version", "v"])
    assert result.exit_code == 1
    assert "nope@v not found" in result.output


def test_describe_shows_conda_channels_and_env(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, ["describe", "fe_examples.ffmpeg_version"])
    assert result.exit_code == 0, result.output
    assert "env:       conda" in result.output
    assert "channels: conda-forge" in result.output

    result = runner.invoke(functions.app, ["describe", "fe_examples.minilm_embedding"])
    assert "HF_HOME=/tmp/hf_cache" in result.output
    assert "output:    fixed_size_list<float32>[384]" in result.output


def test_drop_single_version(conn: FakeConn) -> None:
    result = runner.invoke(
        functions.app,
        ["drop", "fe_examples.text_stats", "--version", "fv_old", "--yes"],
    )
    assert result.exit_code == 0, result.output
    assert "dropped fe_examples.text_stats@fv_old" in result.output
    assert conn.dropped_functions == [("fe_examples.text_stats", "fv_old")]
    assert [
        f.version for f in conn.functions if f.name == "fe_examples.text_stats"
    ] == ["fv_new"]


def test_drop_all_versions_confirms(conn: FakeConn) -> None:
    result = runner.invoke(
        functions.app, ["drop", "fe_examples.text_stats", "--all-versions"], input="n\n"
    )
    assert result.exit_code != 0
    assert conn.dropped_functions == []

    result = runner.invoke(
        functions.app, ["drop", "fe_examples.text_stats", "--all-versions"], input="y\n"
    )
    assert result.exit_code == 0, result.output
    assert "- fe_examples.text_stats@fv_new" in result.output
    assert "- fe_examples.text_stats@fv_old" in result.output
    assert sorted(conn.dropped_functions) == [
        ("fe_examples.text_stats", "fv_new"),
        ("fe_examples.text_stats", "fv_old"),
    ]


def test_drop_argument_validation_and_failures(conn: FakeConn) -> None:
    result = runner.invoke(functions.app, ["drop", "fe_examples.text_stats", "-y"])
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
    def _boom(name, *, version):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(conn, "drop_function", _boom)
    result = runner.invoke(functions.app, ["drop", "x", "--version", "v", "-y"])
    assert result.exit_code == 1
    assert "skip x@v: catalog down" in result.output

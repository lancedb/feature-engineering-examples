"""Tests for the ``stats`` CLI and its table summarizers."""

from __future__ import annotations

import pyarrow as pa
import pytest
from typer.testing import CliRunner

from fe_examples.ops import _common, stats
from tests._fakes import FakeConn, FakeTable, fake_config, patch_backend

runner = CliRunner()


def _computed_field(name: str, type_: pa.DataType, expr: str) -> pa.Field:
    return pa.field(
        name,
        type_,
        metadata={
            b"computed_column": b"true",
            b"computed_column.kind": b"sql",
            b"computed_column.expression": expr.encode(),
        },
    )


def _images() -> FakeTable:
    rows = [
        {
            "image_id": f"img{i}",
            "caption": f"a cat {i}" if i < 2 else None,
            "embedding": [0.0, 3.0, 4.0] if i != 1 else None,
            "file_size": i * 10,
        }
        for i in range(3)
    ]
    schema = pa.schema(
        [
            pa.field("image_id", pa.string()),
            _computed_field("caption", pa.string(), "blip(image)"),
            pa.field("embedding", pa.list_(pa.float32(), 3)),
            _computed_field("file_size", pa.int64(), "length(image)"),
        ]
    )
    return FakeTable("fe_examples_images", rows, schema=schema, version=3)


def test_summarize_table_reports_everything(capsys) -> None:
    stats._summarize_table(_images(), sample=5)
    out = capsys.readouterr().out
    assert "rows: 3" in out
    assert "version: v3 (3 versions)" in out
    assert "ƒ caption: string  ← sql blip(image)" in out
    assert "ƒ caption ← sql blip(image): filled 2/3" in out
    assert "ƒ file_size ← sql length(image): filled 3/3" in out
    assert "image_ids (showing 3 of 3): img0, img1, img2" in out
    assert (
        "embedding: 3-d float · norms of 2 sampled: min=5.000 max=5.000 avg=5.000"
        in out
    )
    assert "caption sample:" in out
    assert "img0: 'a cat 0'" in out


def test_summarize_table_without_computed_columns_or_samplers(capsys) -> None:
    table = FakeTable("t", [{"id": i} for i in range(7)])
    stats._summarize_table(table, sample=0)
    out = capsys.readouterr().out
    assert "computed columns: none yet" in out
    assert "ids (showing 5 of 7): 0, 1, 2, 3, 4 (+2 more)" in out
    assert "sample:" not in out


def test_summarize_tolerates_version_and_count_failures(capsys) -> None:
    class _Quirky(FakeTable):
        @property
        def version(self):
            raise RuntimeError("no version")

        @version.setter
        def version(self, _v):
            pass

        def list_versions(self):
            raise RuntimeError("no versions")

        def count_rows(self, filter=None):
            if filter:
                raise RuntimeError("no filters")
            return super().count_rows(filter)

    schema = pa.schema(
        [pa.field("x", pa.int64()), _computed_field("y", pa.int64(), "x + 1")]
    )
    stats._summarize_table(_Quirky("t", [{"x": 1, "y": None}], schema=schema), 1)
    out = capsys.readouterr().out
    assert "version: -" in out
    assert "(null count unavailable: RuntimeError)" in out


def test_vector_column_with_no_filled_rows(capsys) -> None:
    schema = pa.schema([pa.field("vec", pa.list_(pa.float32(), 2))])
    stats._summarize_table(FakeTable("t", [{"vec": None}], schema=schema), 5)
    assert "vec: 2-d float · no filled rows in the sample" in capsys.readouterr().out


def test_text_sample_without_id_column_uses_row_index(capsys) -> None:
    schema = pa.schema([pa.field("transcript", pa.large_string())])
    stats._summarize_table(FakeTable("t", [{"transcript": "hello"}], schema=schema), 2)
    out = capsys.readouterr().out
    assert "transcript sample:" in out
    assert "#0: 'hello'" in out


def test_stats_cli_defaults_to_prefixed_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = FakeConn(
        {
            "fe_examples_images": _images(),
            "fineweb_edu": FakeTable("fineweb_edu", [{"text": "x"}]),
            "other": FakeTable("other", [{"a": 1}]),
        }
    )
    patch_backend(monkeypatch, _common, conn, fake_config())

    result = runner.invoke(stats.app, [])
    assert result.exit_code == 0, result.output
    assert "db_uri: db://test" in result.output
    assert "[fe_examples_images]" in result.output
    assert "[fineweb_edu]" not in result.output
    assert "[other]" not in result.output

    result = runner.invoke(stats.app, ["--all-tables", "--sample", "0"])
    assert result.exit_code == 0, result.output
    assert "[fineweb_edu]" in result.output
    assert "caption sample" not in result.output


def test_stats_cli_explicit_tables_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = FakeConn({"other": FakeTable("other", [{"a": 1}])})
    patch_backend(monkeypatch, _common, conn)
    result = runner.invoke(stats.app, ["--table", "other", "--table", "ghost"])
    assert result.exit_code == 0, result.output
    assert "[other]" in result.output and "rows: 1" in result.output
    assert "[ghost]" in result.output and "(table not found)" in result.output


def test_stats_cli_reports_no_example_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_backend(monkeypatch, _common, FakeConn({"fineweb_edu": FakeTable()}))
    result = runner.invoke(stats.app, [])
    assert result.exit_code == 0, result.output
    assert "(no example tables with prefix 'fe_examples_')" in result.output

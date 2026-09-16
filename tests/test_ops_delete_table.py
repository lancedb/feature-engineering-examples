"""Tests for the ``delete-table`` CLI: picker, confirmation, and the refusals."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from fe_examples.ops import _common, delete_table
from tests._fakes import FakeConn, FakeTable, patch_backend

runner = CliRunner()


def _conn() -> FakeConn:
    return FakeConn(
        {
            "fe_examples_videos": FakeTable(rows=[{"a": 1}, {"a": 2}]),
            "fe_examples_clips": FakeTable(rows=[{"a": 1}] * 5),
            "fe_examples_images": FakeTable(rows=[{"a": 1}] * 3),
            "fineweb_edu": FakeTable(rows=[{"text": "x"}]),
            "unrelated": FakeTable(),
        }
    )


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> FakeConn:
    fake = _conn()
    patch_backend(monkeypatch, _common, fake)
    return fake


def test_lists_deletable_tables_and_deletes_the_selected_number(conn: FakeConn) -> None:
    # Sorted deletable listing: 1. clips  2. images  3. videos -> pick #3, confirm.
    result = runner.invoke(delete_table.app, [], input="3\ny\n")
    assert result.exit_code == 0, result.output
    assert "db_uri: db://test" in result.output
    assert "1. fe_examples_clips" in result.output
    assert "3. fe_examples_videos" in result.output
    assert "fineweb_edu" not in result.output
    assert "unrelated" not in result.output
    assert "fe_examples_videos: 2 rows" in result.output
    assert "Are you sure you want to delete fe_examples_videos?" in result.output
    assert conn.dropped == ["fe_examples_videos"]


def test_selecting_by_name_deletes_that_table(conn: FakeConn) -> None:
    result = runner.invoke(delete_table.app, [], input="fe_examples_clips\ny\n")
    assert result.exit_code == 0, result.output
    assert conn.dropped == ["fe_examples_clips"]


def test_table_argument_skips_the_picker_but_still_confirms(conn: FakeConn) -> None:
    result = runner.invoke(delete_table.app, ["fe_examples_images"], input="y\n")
    assert result.exit_code == 0, result.output
    assert "Tables:" not in result.output
    assert "Are you sure you want to delete fe_examples_images?" in result.output
    assert conn.dropped == ["fe_examples_images"]


def test_yes_flag_skips_the_confirmation(conn: FakeConn) -> None:
    result = runner.invoke(delete_table.app, ["fe_examples_images", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Are you sure" not in result.output
    assert "dropped fe_examples_images" in result.output
    assert conn.dropped == ["fe_examples_images"]


def test_declining_the_confirmation_drops_nothing(conn: FakeConn) -> None:
    result = runner.invoke(delete_table.app, [], input="fe_examples_images\nn\n")
    assert result.exit_code != 0
    assert conn.dropped == []


def test_unknown_or_out_of_range_choice_drops_nothing(conn: FakeConn) -> None:
    result = runner.invoke(delete_table.app, [], input="nope\n")
    assert result.exit_code == 1
    assert "no such table" in result.output
    assert conn.dropped == []

    result = runner.invoke(delete_table.app, [], input="9\n")
    assert result.exit_code == 1
    assert conn.dropped == []


def test_protected_and_unprefixed_arguments_are_refused(conn: FakeConn) -> None:
    result = runner.invoke(delete_table.app, ["fineweb_edu", "--yes"])
    assert result.exit_code == 1
    assert (
        "fineweb_edu is not an example table (prefix 'fe_examples_'); "
        "refusing to drop it"
    ) in result.output
    assert conn.dropped == []

    result = runner.invoke(delete_table.app, ["unrelated", "--yes"])
    assert result.exit_code == 1
    assert "unrelated is not an example table" in result.output
    assert conn.dropped == []


def test_unknown_table_argument_drops_nothing(conn: FakeConn) -> None:
    result = runner.invoke(delete_table.app, ["nope", "--yes"])
    assert result.exit_code == 1
    assert "no table named 'nope'" in result.output
    assert conn.dropped == []


def test_empty_backend_reports_no_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = FakeConn({"fineweb_edu": FakeTable()})
    patch_backend(monkeypatch, _common, empty)
    result = runner.invoke(delete_table.app, [])
    assert result.exit_code == 0, result.output
    assert "(no example tables with prefix 'fe_examples_')" in result.output
    assert empty.dropped == []


def test_row_count_is_cosmetic(conn: FakeConn) -> None:
    assert delete_table._row_count(conn, "fe_examples_videos") == 2
    assert delete_table._row_count(conn, "ghost") is None
    result = runner.invoke(delete_table.app, ["fe_examples_videos", "-y"])
    assert "fe_examples_videos: 2 rows" in result.output

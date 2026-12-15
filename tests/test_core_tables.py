"""Tests for core/tables.py: prefix rules, computed-column metadata, snapshots, writes."""

from __future__ import annotations

import json

import pyarrow as pa
import pytest

from fe_examples.core import tables
from tests._fakes import FakeConn, FakeTable, fake_config


def _computed_schema() -> pa.Schema:
    bindings = {
        "bindings": [
            {
                "binding_id": "b1",
                "function": {"name": "text_stats", "version": "fv_1"},
            }
        ]
    }
    return pa.schema(
        [
            pa.field("text", pa.string()),
            pa.field(
                "char_count",
                pa.int64(),
                metadata={
                    b"computed_column": b"true",
                    b"computed_column.kind": b"sql",
                    b"computed_column.expression": b"length(text)",
                    b"computed_column.inputs": json.dumps(["text"]).encode(),
                },
            ),
            pa.field(
                "word_count",
                pa.int64(),
                metadata={
                    b"computed_column": b"true",
                    b"computed_column.kind": b"function",
                    b"computed_column.function.binding_id": b"b1",
                },
            ),
            pa.field(
                "orphan",
                pa.int64(),
                metadata={
                    b"computed_column": b"true",
                    b"computed_column.kind": b"function",
                    b"computed_column.function.binding_id": b"missing",
                },
            ),
            pa.field("plain", pa.int64(), metadata={b"computed_column": b"false"}),
        ],
        metadata={b"lancedb::function_bindings": json.dumps(bindings).encode()},
    )


def test_computed_columns_reads_field_and_schema_metadata():
    computed = tables.computed_columns(_computed_schema())
    assert set(computed) == {"char_count", "word_count", "orphan"}
    sql = computed["char_count"]
    assert sql.kind == "sql"
    assert sql.expression == "length(text)"
    assert sql.inputs == ("text",)
    assert sql.describe() == "sql length(text)"
    fn = computed["word_count"]
    assert fn.kind == "function"
    assert fn.function_ref == "text_stats@fv_1"
    assert fn.describe() == "function text_stats@fv_1"
    assert computed["orphan"].function_ref is None
    assert computed["orphan"].describe() == "function ?"
    assert tables.base_columns(_computed_schema()) == ["text", "plain"]


def test_computed_columns_tolerates_bad_metadata():
    schema = pa.schema(
        [
            pa.field(
                "x",
                pa.int64(),
                metadata={
                    b"computed_column": b"true",
                    b"computed_column.inputs": b"not json",
                },
            )
        ],
        metadata={b"lancedb::function_bindings": b"{broken"},
    )
    computed = tables.computed_columns(schema)
    assert computed["x"].kind == "unknown"
    assert computed["x"].inputs == ()
    assert computed["x"].describe() == "unknown"
    assert tables.computed_columns(pa.schema([pa.field("a", pa.int64())])) == {}


def test_binding_refs_accepts_dict_form():
    bindings = {"b1": {"function": {"name": "f", "version": "v"}}, "bad": 3}
    schema = pa.schema(
        [pa.field("a", pa.int64())],
        metadata={b"lancedb::function_bindings": json.dumps(bindings).encode()},
    )
    assert tables._binding_refs(schema) == {"b1": "f@v"}


def test_schema_lines_marks_computed_columns():
    lines = tables.schema_lines(_computed_schema())
    assert lines[0] == "text: string"
    assert lines[1] == "ƒ char_count: int64  ← sql length(text)"
    assert lines[2] == "ƒ word_count: int64  ← function text_stats@fv_1"
    assert lines[-1] == "plain: int64"


def test_prefix_rules_with_protected_names_and_empty_prefix():
    cfg = fake_config()
    names = ["fe_examples_images", "fineweb_edu", "other", "fe_examples_a"]
    assert tables.is_example_table("fe_examples_images", cfg)
    assert not tables.is_example_table("other", cfg)
    assert not tables.is_example_table("fineweb_edu", cfg)
    assert tables.example_tables(names, cfg) == (
        ["fe_examples_a", "fe_examples_images"],
        ["fineweb_edu"],
    )
    assert tables.deletable_tables(names, cfg) == [
        "fe_examples_a",
        "fe_examples_images",
    ]

    bare = fake_config(table_prefix="")
    assert tables.deletable_tables(names, bare) == [
        "fe_examples_a",
        "fe_examples_images",
        "other",
    ]
    assert "fineweb_edu" not in tables.deletable_tables(names, bare)
    assert tables.is_protected("fineweb_edu")


def test_table_exists_falls_back_to_open():
    conn = FakeConn({"t": FakeTable("t")})
    assert tables.table_exists(conn, "t")
    assert not tables.table_exists(conn, "nope")

    class _NoNames:
        def table_names(self):
            raise RuntimeError("unsupported")

        def open_table(self, name):
            if name != "t":
                raise ValueError("missing")

    assert tables.table_exists(_NoNames(), "t")
    assert not tables.table_exists(_NoNames(), "x")


def _source(n: int = 5) -> FakeConn:
    rows = [{"id": i, "text": f"t{i}", "score": i * 0.5} for i in range(n)]
    return FakeConn({"src": FakeTable("src", rows)})


def test_snapshot_table_pages_and_limits():
    conn = _source(5)
    tables.snapshot_table(conn, "src", "dst", columns=["id", "text"], page_size=2)
    dst = conn.tables["dst"]
    assert conn.created == ["dst"]
    assert [r["id"] for r in dst.rows] == [0, 1, 2, 3, 4]
    assert all(set(r) == {"id", "text"} for r in dst.rows)
    # 2 + 2 + 1 rows: three batches reach the table (create, then two appends)
    assert [b.num_rows for b in dst.appended] == [2, 2, 1]

    conn = _source(5)
    tables.snapshot_table(conn, "src", "dst", limit=3, page_size=2, sleep_s=0)
    assert [r["id"] for r in conn.tables["dst"].rows] == [0, 1, 2]


def test_snapshot_table_where_and_default_columns():
    conn = _source(3)
    conn.tables["src"].rows[1]["text"] = None
    tables.snapshot_table(conn, "src", "dst", where="text IS NOT NULL")
    assert conn.tables["src"].wheres == ["text IS NOT NULL"]
    assert [r["id"] for r in conn.tables["dst"].rows] == [0, 2]
    assert set(conn.tables["dst"].rows[0]) == {"id", "text", "score"}


def test_snapshot_table_keeps_the_source_types_and_drops_bindings():
    wave = pa.list_(pa.field("item", pa.float32(), nullable=False))
    schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field(
                "audio",
                wave,
                metadata={
                    tables.META_COMPUTED: b"true",
                    tables.META_BINDING_ID: b"7",
                    b"computed_refresh.definition_version": b"3",
                    b"other": b"kept",
                },
            ),
        ]
    )
    src = FakeTable("src", [{"id": "a", "audio": None}, {"id": "b", "audio": [0.5]}])
    src._set_schema(schema)
    conn = FakeConn({"src": src})
    tables.snapshot_table(conn, "src", "dst", page_size=1)
    first, second = conn.tables["dst"].appended
    # An all-NULL page would otherwise be typed null, and floats as double.
    assert first.schema.field("audio").type == wave
    assert second.schema.field("audio").type == wave
    assert first.schema.field("audio").metadata == {b"other": b"kept"}
    assert first.schema.field("id").metadata is None


def test_snapshot_table_refuses_same_name_protected_target_and_empty_result():
    conn = _source(2)
    with pytest.raises(ValueError, match="differ"):
        tables.snapshot_table(conn, "src", "src")
    with pytest.raises(PermissionError, match="fineweb_edu"):
        tables.snapshot_table(conn, "src", "fineweb_edu")
    assert conn.created == []
    empty = FakeConn({"src": FakeTable("src", [])})
    with pytest.raises(RuntimeError, match="selected no rows"):
        tables.snapshot_table(empty, "src", "dst")


def test_write_table_creates_from_the_schema_and_adds_every_batch():
    # A remote create_table with data is one request, capped at 256 MiB by the
    # client; add uploads in parts. So no data may ride on the create.
    calls: list[dict] = []

    class Recording(FakeConn):
        def create_table(self, name, data=None, **kwargs):
            calls.append({"data": data, **kwargs})
            return super().create_table(name, data=data, **kwargs)

    batches = [pa.RecordBatch.from_pylist([{"a": i}]) for i in range(3)]
    conn = Recording({})
    tables.write_table(conn, "t", batches, sleep_s=0)
    assert calls == [{"data": None, "schema": batches[0].schema}]
    assert [r["a"] for r in conn.tables["t"].rows] == [0, 1, 2]
    # lancedb retries each add itself and never replays an ambiguous commit.
    assert conn.tables["t"].add_retries == [5, 5, 5]


def test_write_table_overwrite_drops_the_old_tables_clones():
    rows = [{"a": 1}]
    conn = FakeConn(
        {
            n: FakeTable(n, rows)
            for n in ("t", "t__embedding", "t__caption", "t2", "t_x", "u__t")
        }
    )
    batch = pa.RecordBatch.from_pylist([{"a": 2}])
    tables.write_table(conn, "t", [batch], overwrite=False)
    assert conn.dropped == []  # an append keeps them: the rows are still there
    tables.write_table(conn, "t", [batch], sleep_s=0)
    assert conn.dropped == ["t", "t__caption", "t__embedding"]
    assert set(conn.tables) == {"t", "t2", "t_x", "u__t"}


def test_write_table_reads_a_generator_one_batch_at_a_time():
    read: list[int] = []

    def batches():
        for i in range(3):
            read.append(i)
            yield pa.RecordBatch.from_pylist([{"a": i}])

    conn = FakeConn({})
    tables.write_table(conn, "t", batches())
    assert read == [0, 1, 2]
    assert [r["a"] for r in conn.tables["t"].rows] == [0, 1, 2]
    with pytest.raises(ValueError, match="at least one batch"):
        tables.write_table(conn, "u", iter([]))


def test_write_table_never_resends_a_failed_add():
    class LostAnswer(FakeTable):
        def add(self, data, *, retries=None):
            super().add(data, retries=retries)
            raise TimeoutError("committed, but the answer was lost")

    class Conn(FakeConn):
        def create_table(self, name, data=None, **kwargs):
            self.created.append(name)
            self.tables[name] = LostAnswer(name)
            return self.tables[name]

    conn = Conn({})
    with pytest.raises(TimeoutError):
        tables.write_table(conn, "t", [pa.RecordBatch.from_pylist([{"a": 1}])])
    assert len(conn.tables["t"].appended) == 1  # sent once, not five times


def test_write_table_overwrite_vs_append_and_protected_guard():
    batch = pa.RecordBatch.from_pylist([{"a": 1}])
    conn = FakeConn({"t": FakeTable("t", [{"a": 0}])})
    tables.write_table(conn, "t", [batch, batch], overwrite=True, sleep_s=0)
    assert conn.dropped == ["t"]
    assert conn.created == ["t"]
    assert [r["a"] for r in conn.tables["t"].rows] == [1, 1]

    tables.write_table(conn, "t", [batch], overwrite=False, sleep_s=0)
    assert conn.dropped == ["t"]  # not dropped again
    assert [r["a"] for r in conn.tables["t"].rows] == [1, 1, 1]

    with pytest.raises(PermissionError):
        tables.write_table(conn, "fineweb_edu", [batch])
    with pytest.raises(ValueError, match="at least one batch"):
        tables.write_table(conn, "x", [])

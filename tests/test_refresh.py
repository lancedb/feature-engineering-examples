"""The register → bind → refresh flow against the fakes."""

from __future__ import annotations

from datetime import timedelta

import pyarrow as pa
import pytest
from lancedb.exceptions import JobFailedError

from fe_examples.core.refresh import (
    FunctionBindingConflict,
    RefreshOutcome,
    add_computed_columns,
    add_function_column,
    is_binding_conflict,
)
from fe_examples.examples._shared.minilm import build_minilm_udf
from fe_examples.examples.fineweb.sql_features import SQL_FEATURES
from fe_examples.examples.fineweb.text_stats import STATS_FIELDS, build_text_stats_udf
from tests._fakes import (
    CONFLICT_MESSAGE,
    FakeConn,
    FakeFailure,
    FakeJob,
    FakeTable,
    refresh_result,
)

ROWS = [{"id": i, "text": f"doc {i}", "token_count": 100 + i} for i in range(4)]
T = timedelta(minutes=1)


def _conn(**table_kwargs) -> tuple[FakeConn, FakeTable]:
    table = FakeTable("fe_examples_fineweb_sample", ROWS, **table_kwargs)
    return FakeConn({table.name: table}), table


def _scalar_udf_def():
    """A minimal stand-in whose output_columns() reports a scalar."""

    class Output:
        kind = "scalar"
        fields = ()

    class Signature:
        output = Output()

    class RR:
        signature = Signature()

    class Def:
        registration_request = RR()

    return Def()


def test_add_computed_columns_declares_missing_in_order_and_refreshes() -> None:
    conn, table = _conn()
    outcomes = add_computed_columns(
        conn=conn, table_name=table.name, exprs=SQL_FEATURES, timeout=T, poll_s=0
    )
    assert table.computed_declared == [SQL_FEATURES]
    assert table.refreshed == list(SQL_FEATURES)
    assert [o.columns for o in outcomes] == [[c] for c in SQL_FEATURES]
    assert all(o.declared for o in outcomes)
    assert outcomes[0].null_counts == {"char_count": 0}
    assert outcomes[0].result.rows_assigned == len(ROWS)
    # second run: nothing declared, refresh only
    again = add_computed_columns(
        conn=conn, table_name=table.name, exprs=SQL_FEATURES, timeout=T, poll_s=0
    )
    assert table.computed_declared == [SQL_FEATURES]
    assert not any(o.declared for o in again)


def test_scalar_function_column_flow(cfg) -> None:
    conn, table = _conn()
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_minilm_udf(cfg),
        inputs={"text": "text"},
        output="embedding",
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    assert isinstance(out, RefreshOutcome)
    assert out.columns == ["embedding"] and out.declared
    assert out.function.name == "minilm_embedding"
    assert table.refreshed == ["embedding"]
    (binding,) = table.added_columns
    assert list(binding) == ["embedding"]
    assert out.null_counts == {"embedding": 0}
    assert "rows_assigned 4" in out.summary()
    # incremental re-run: no new binding, refresh only
    out2 = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_minilm_udf(cfg),
        inputs={"text": "text"},
        output="embedding",
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    # Registered again (0.41+ catalogs report no runtime to match on), and the
    # content-addressed server hands back the version the column is bound to.
    assert (
        not out2.declared
        and len(table.added_columns) == 1
        and len(conn.registered) == 2
        and out2.function.version == out.function.version
    )


def test_struct_expands_into_siblings_and_computed_first(cfg) -> None:
    conn, table = _conn()
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_text_stats_udf(cfg),
        inputs={"text": "text"},
        output={f: f for f in STATS_FIELDS},
        computed_first=SQL_FEATURES,
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    assert table.computed_declared == [SQL_FEATURES]
    assert out.columns == list(STATS_FIELDS)
    assert set(STATS_FIELDS) <= set(table.schema.names)
    # SQL columns refreshed first, then the struct through its first sibling only
    assert table.refreshed == [*SQL_FEATURES, "word_count"]
    assert out.null_counts == dict.fromkeys(STATS_FIELDS, 0)


def test_struct_can_land_in_one_column(cfg) -> None:
    conn, table = _conn()
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_text_stats_udf(cfg),
        inputs={"text": "text"},
        output="stats",
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    assert out.columns == ["stats"] and table.schema.names[-1] == "stats"


def _bind_embedding(conn, cfg, table) -> None:
    add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_minilm_udf(cfg),
        inputs={"text": "text"},
        output="embedding",
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )


def test_sql_after_function_column_is_declared(cfg) -> None:
    """The server accepts SQL columns on a table that has a Function column."""
    conn, table = _conn()
    _bind_embedding(conn, cfg, table)
    outcomes = add_computed_columns(
        conn=conn, table_name=table.name, exprs=SQL_FEATURES, timeout=T, poll_s=0
    )
    assert table.computed_declared == [SQL_FEATURES]
    assert [o.columns for o in outcomes] == [[c] for c in SQL_FEATURES]
    assert table.schema.names[-len(SQL_FEATURES) :] == list(SQL_FEATURES)


def test_sql_refused_by_an_older_server_is_a_binding_conflict(cfg) -> None:
    conn, table = _conn(refuses_after_binding=True)
    _bind_embedding(conn, cfg, table)
    with pytest.raises(FunctionBindingConflict, match="registered Function bindings"):
        add_computed_columns(
            conn=conn, table_name=table.name, exprs=SQL_FEATURES, timeout=T, poll_s=0
        )


def test_second_binding_lands_on_the_same_table(cfg) -> None:
    conn, table = _conn()
    _bind_embedding(conn, cfg, table)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_text_stats_udf(cfg),
        inputs={"text": "text"},
        output={f: f for f in STATS_FIELDS},
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    assert out.table_name == table.name and out.cloned_from is None
    assert {"embedding", *STATS_FIELDS} <= set(table.schema.names)
    assert not [n for n in conn.tables if "__" in n]


def test_second_binding_clones_the_table_when_refused(cfg) -> None:
    conn, table = _conn(refuses_after_binding=True)
    add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_minilm_udf(cfg),
        inputs={"text": "text"},
        output="embedding",
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_text_stats_udf(cfg),
        inputs={"text": "text"},
        output={f: f for f in STATS_FIELDS},
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    clone = f"{table.name}__word_count"
    assert out.table_name == clone and out.cloned_from == table.name
    assert clone in conn.tables
    cloned = conn.tables[clone]
    # only base columns were copied, not the first Function output
    assert "embedding" not in cloned.schema.names
    assert set(STATS_FIELDS) <= set(cloned.schema.names)
    assert len(cloned.rows) == len(ROWS)
    assert "cloned from" in out.summary()


def test_second_binding_can_fail_instead(cfg) -> None:
    conn, table = _conn(refuses_after_binding=True)
    add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_minilm_udf(cfg),
        inputs={"text": "text"},
        output="embedding",
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    with pytest.raises(FunctionBindingConflict):
        add_function_column(
            conn=conn,
            cfg=cfg,
            table_name=table.name,
            udf_def=build_text_stats_udf(cfg),
            inputs={"text": "text"},
            output="stats",
            register_timeout=T,
            refresh_timeout=T,
            poll_s=0,
            on_conflict="fail",
        )
    assert f"{table.name}__stats" not in conn.tables


def test_partial_existing_columns_is_an_error(cfg) -> None:
    conn, table = _conn()
    table.rows = [dict(r, word_count=None) for r in ROWS]
    table._schema = None
    with pytest.raises(RuntimeError, match="some but not all"):
        add_function_column(
            conn=conn,
            cfg=cfg,
            table_name=table.name,
            udf_def=build_text_stats_udf(cfg),
            inputs={"text": "text"},
            output={f: f for f in STATS_FIELDS},
            register_timeout=T,
            refresh_timeout=T,
            poll_s=0,
        )


def test_failed_refresh_logs_and_reraises(cfg, caplog) -> None:
    failing = FakeJob(
        "job-x",
        state="failed",
        failure=FakeFailure(phase="execute", message="worker died", retryable=True),
        events_rows=[
            {"state": "claim", "emitted_by": "w1"},
            {"state": "failed", "emitted_by": "w1"},
        ],
    )
    conn, table = _conn(refresh_job=failing)
    with caplog.at_level("ERROR"), pytest.raises(JobFailedError, match="worker died"):
        add_function_column(
            conn=conn,
            cfg=cfg,
            table_name=table.name,
            udf_def=build_minilm_udf(cfg),
            inputs={"text": "text"},
            output="embedding",
            register_timeout=T,
            refresh_timeout=T,
            poll_s=0,
        )
    assert "phase=execute retryable=True — worker died" in caplog.text
    assert "state=failed" in caplog.text


def test_all_null_sibling_is_refreshed_directly(cfg) -> None:
    conn, table = _conn(refresh_result=refresh_result(assigned=4))
    # The fake fills every column named in refresh_column_async; simulate the
    # struct refresh leaving one sibling untouched by pre-seeding the others.
    original = table.refresh_column_async

    def only_first(column: str):
        job = original(column)
        if column == "word_count":
            for r in table.rows:
                r["type_token_ratio"] = None
        return job

    table.refresh_column_async = only_first  # type: ignore[method-assign]
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_text_stats_udf(cfg),
        inputs={"text": "text"},
        output={f: f for f in STATS_FIELDS},
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    assert table.refreshed == ["word_count", "type_token_ratio"]
    assert out.null_counts["type_token_ratio"] == 0


def test_is_binding_conflict() -> None:
    assert is_binding_conflict(ValueError(CONFLICT_MESSAGE))
    assert not is_binding_conflict(ValueError("something else"))


def test_bind_passes_initialization_values_beside_the_columns(cfg) -> None:
    """Initialization fields are constants of the binding, not column refs."""
    from fe_examples.core.refresh import _bind

    seen = {}

    class FakeApp:
        def rename(self, columns):
            return self

    def fake_fn(**kwargs):
        seen.update(kwargs)
        return FakeApp()

    _transforms, columns = _bind(
        fake_fn,
        {"image": "frame"},
        "embedding",
        _scalar_udf_def(),
        {"model_name": "ViT-L-14"},
    )
    assert columns == ["embedding"]
    assert seen["model_name"] == "ViT-L-14"  # a plain constant
    assert hasattr(seen["image"], "_column_path") or seen["image"] is not None


def test_bind_rejects_a_name_that_is_both_column_and_constant(cfg) -> None:
    from fe_examples.core.refresh import _bind

    with pytest.raises(ValueError, match="both bound to columns"):
        _bind(
            lambda **k: None, {"text": "body"}, "out", _scalar_udf_def(), {"text": "x"}
        )


def test_real_function_version_binding_splits_columns_from_constants(cfg) -> None:
    """The real lancedb binding path, not a fake: columns vs initialization."""
    from lancedb import col

    from fe_examples.examples._shared.clip import build_clip_udf
    from tests._fakes import function_version_from

    fv = function_version_from(build_clip_udf(cfg))
    app = fv(image=col("frame"), model_name="ViT-L-14")
    assert [i.model_dump() for i in app.inputs] == [
        {"parameter": "image", "kind": "column", "value": {"path": "frame"}}
    ]
    assert app.initialization == {"model_name": "ViT-L-14"}

    with pytest.raises(TypeError, match="unknown arguments"):
        fv(image=col("frame"), bogus="x")
    with pytest.raises(TypeError, match="missing inputs"):
        fv(model_name="x")
    with pytest.raises(TypeError, match="takes a constant, not a column"):
        fv(image=col("frame"), model_name=col("other"))


# --- stale bindings -----------------------------------------------------------


def _initialization(values: dict) -> str:
    """A binding's initialization as lancedb stores it: base64 of a one-row IPC stream."""
    import base64

    table = pa.Table.from_pylist([values])
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return base64.b64encode(sink.getvalue().to_pybytes()).decode()


def _schema_with_binding(
    column: str, name: str, version: str, initialization: dict | None = None
) -> pa.Schema:
    import json

    from fe_examples.core.tables import SCHEMA_META_BINDINGS

    entry = {
        "binding_id": "fb_1",
        "function": {"name": name, "version": version},
        "outputs": [{"output_name": column, "result_field": "$value"}],
    }
    if initialization is not None:
        entry["initialization"] = _initialization(initialization)
    bindings = {"version": 1, "bindings": [entry]}
    return pa.schema(
        [pa.field(column, pa.int64())],
        metadata={SCHEMA_META_BINDINGS: json.dumps(bindings).encode()},
    )


class _Fn:
    def __init__(self, name: str, version: str):
        self.name, self.version = name, version


class _Tbl:
    def __init__(self, schema: pa.Schema):
        self.schema = schema


def test_stale_binding_is_refused_with_a_way_forward() -> None:
    from fe_examples.core.refresh import (
        StaleFunctionBinding,
        _check_binding_is_current,
    )

    table = _Tbl(_schema_with_binding("embedding", "clip_image_embedding", "1"))
    with pytest.raises(StaleFunctionBinding) as excinfo:
        _check_binding_is_current(
            table, ["embedding"], _Fn("clip_image_embedding", "2"), "images"
        )
    message = str(excinfo.value)
    assert "bound to clip_image_embedding@1" in message
    assert "built clip_image_embedding@2" in message
    # The message has to say what to do, since there is no rebind and no drop.
    assert "Drop the table and re-ingest" in message


def test_changed_settings_are_refused_with_a_way_forward() -> None:
    from fe_examples.core.refresh import (
        StaleFunctionBinding,
        _check_binding_is_current,
    )

    fn = _Fn("minilm_embedding", "1")
    # Omitted values are stored as NULL: the Function's defaults.
    table = _Tbl(
        _schema_with_binding(
            "embedding", "minilm_embedding", "1", {"model_id": None, "dim": None}
        )
    )
    _check_binding_is_current(table, ["embedding"], fn, "products")
    _check_binding_is_current(table, ["embedding"], fn, "products", initialization={})
    with pytest.raises(StaleFunctionBinding) as excinfo:
        _check_binding_is_current(
            table,
            ["embedding"],
            fn,
            "products",
            remedy="Drop the table and re-ingest.",
            initialization={"model_id": "all-MiniLM-L12-v2"},
        )
    message = str(excinfo.value)
    assert "bound with the defaults" in message
    assert "asked for model_id='all-MiniLM-L12-v2'" in message
    assert "Drop the table and re-ingest." in message

    table = _Tbl(
        _schema_with_binding(
            "embedding", "minilm_embedding", "1", {"model_id": "all-MiniLM-L12-v2"}
        )
    )
    _check_binding_is_current(
        table,
        ["embedding"],
        fn,
        "products",
        initialization={"model_id": "all-MiniLM-L12-v2"},
    )
    with pytest.raises(StaleFunctionBinding, match="bound with model_id="):
        _check_binding_is_current(table, ["embedding"], fn, "products")


def test_matching_binding_passes() -> None:
    from fe_examples.core.refresh import _check_binding_is_current

    table = _Tbl(_schema_with_binding("embedding", "clip_image_embedding", "2"))
    _check_binding_is_current(
        table, ["embedding"], _Fn("clip_image_embedding", "2"), "images"
    )


def test_unreadable_binding_metadata_does_not_block() -> None:
    from fe_examples.core.refresh import _check_binding_is_current

    table = _Tbl(pa.schema([pa.field("embedding", pa.int64())]))  # no metadata
    _check_binding_is_current(
        table, ["embedding"], _Fn("clip_image_embedding", "2"), "images"
    )


def test_clone_fallback_reuses_an_existing_clone(cfg) -> None:
    """A re-run must not re-snapshot the clone: that wipes and recomputes every row."""
    conn, table = _conn(refuses_after_binding=True)
    add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_text_stats_udf(cfg),
        inputs={"text": "text"},
        output={f: f for f in STATS_FIELDS},
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    args = dict(
        conn=conn,
        cfg=cfg,
        table_name=table.name,
        udf_def=build_minilm_udf(cfg),
        inputs={"text": "text"},
        output="embedding",
        register_timeout=T,
        refresh_timeout=T,
        poll_s=0,
    )
    first = add_function_column(**args)
    clone = f"{table.name}__embedding"
    assert first.table_name == clone and first.declared
    second = add_function_column(**args)
    assert second.table_name == clone and second.cloned_from == table.name
    assert not second.declared and conn.created.count(clone) == 1

"""Arrow schema builders."""

from __future__ import annotations

import pyarrow as pa
import pytest

from fe_examples.core.types import (
    blob_column,
    blob_values,
    float_list,
    input_schema,
    list_of_struct,
    nullable_input,
    output_columns,
    output_kind,
    struct_out,
    vector,
)
from fe_examples.examples._shared.minilm import build_minilm_udf
from fe_examples.examples.fineweb.text_stats import build_text_stats_udf


def test_vector_shape() -> None:
    f = vector("embedding", 3)
    assert not f.nullable
    assert pa.types.is_fixed_size_list(f.type) and f.type.list_size == 3
    assert f.type.value_field.name == "item" and not f.type.value_field.nullable
    with pytest.raises(ValueError):
        vector("x", 0)


def test_float_list_and_nullable_input() -> None:
    f = float_list("audio")
    assert pa.types.is_list(f.type) and f.type.value_type == pa.float32()
    n = nullable_input("text", pa.string())
    assert n.nullable and n.name == "text"
    assert input_schema(n).names == ["text"]


def test_blob_column_and_values_round_trip() -> None:
    from lancedb.schema import is_blob_v2_field

    field = blob_column("video")
    assert is_blob_v2_field(field) and field.nullable
    # A Blob V2 input is what gets a `BlobReader` instead of a materialized
    # `bytes` value, so one oversized row cannot blow the per-row budget.
    assert input_schema(field).names == ["video"]

    array = blob_values(field, [b"abc", None])
    assert array.type == field.type
    assert array.storage.to_pylist() == [
        {"data": b"abc", "uri": None, "position": None, "size": None},
        None,
    ]


def test_struct_out_and_list_of_struct() -> None:
    s = struct_out(a=pa.int64(), b=pa.field("b", pa.string(), nullable=True))
    assert s.names == ["a", "b"]
    assert not s.field("a").nullable and s.field("b").nullable
    ls = list_of_struct("pages", page_number=pa.int32(), text=pa.string())
    assert pa.types.is_list(ls.type) and pa.types.is_struct(ls.type.value_type)
    assert [f.name for f in ls.type.value_type] == ["page_number", "text"]
    with pytest.raises(ValueError):
        struct_out()
    with pytest.raises(ValueError):
        list_of_struct("x")


def test_output_columns_from_definitions(cfg) -> None:
    struct_def = build_text_stats_udf(cfg)
    assert output_kind(struct_def) == "named_struct"
    assert output_columns(struct_def, "ignored") == [
        "word_count",
        "sentence_count",
        "avg_word_len",
        "type_token_ratio",
    ]
    scalar_def = build_minilm_udf(cfg)
    assert output_kind(scalar_def) == "scalar"
    assert output_columns(scalar_def, "embedding") == ["embedding"]


def test_every_function_declares_nullable_inputs(cfg) -> None:
    """Every column on the cluster is nullable, so every input must be too.

    A bare ``value: int`` hint declares a *non-nullable* parameter, which the
    server refuses to bind to any normally-created column:

        Function input 'value' type or nullability does not match
        registered parameter 'value'

    The failure only appears at bind time against a real cluster, so this
    catches it here instead. Builders are discovered by import, so a new
    Function is covered the moment it exists.
    """
    import importlib
    import inspect
    import pkgutil

    import fe_examples.examples as examples_pkg

    builders: list[tuple[str, object]] = []
    for info in pkgutil.walk_packages(
        examples_pkg.__path__, prefix=examples_pkg.__name__ + "."
    ):
        module = importlib.import_module(info.name)
        for name, obj in vars(module).items():
            if (
                name.startswith("build_")
                and name.endswith("_udf")
                and inspect.isfunction(obj)
                and obj.__module__ == info.name
            ):
                builders.append((f"{info.name}.{name}", obj))

    assert builders, "no Function builders discovered"
    offenders = []
    for label, build in builders:
        udf_def = build(cfg)
        for param in udf_def.registration_request.signature.inputs:
            if not param.nullable:
                offenders.append(f"{label}: {param.name!r}")
    assert not offenders, (
        "these Function inputs are non-nullable and cannot bind to a cluster "
        f"column: {offenders}. Use input_schema(nullable_input(...))."
    )

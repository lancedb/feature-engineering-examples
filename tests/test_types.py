"""Arrow schema builders."""

from __future__ import annotations

import pyarrow as pa
import pytest

from fe_examples.core.types import (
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

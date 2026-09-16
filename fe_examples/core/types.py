"""Arrow schema builders for Function inputs and outputs.

The ``@udf`` decorator infers simple types from annotations (``str``, ``int``,
``float``, ``bytes``, ``list[float]``…) but anything richer — a fixed-size
vector, a struct that expands into sibling columns, a nullable input — needs an
explicit ``input_schema`` + ``output_schema`` pair. These helpers build them
with the shapes the Function grammar accepts:

* list children must be a non-nullable field named ``item``;
* outputs are non-nullable (return a neutral value, never ``None``);
* named-struct outputs are a ``pa.Schema`` whose fields become the result fields.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa


def _item(value: pa.DataType) -> pa.Field:
    return pa.field("item", value, nullable=False)


def vector(name: str, dim: int, value: pa.DataType = pa.float32()) -> pa.Field:
    """A non-nullable ``fixed_size_list<item: value, dim>`` output field (an embedding)."""
    if dim <= 0:
        raise ValueError(f"vector dimension must be positive, got {dim}")
    return pa.field(name, pa.list_(_item(value), dim), nullable=False)


def float_list(name: str, value: pa.DataType = pa.float32()) -> pa.Field:
    """A non-nullable variable-length ``list<item: value>`` output (e.g. a waveform)."""
    return pa.field(name, pa.list_(_item(value)), nullable=False)


def nullable_input(name: str, dtype: pa.DataType) -> pa.Field:
    """An input field that accepts NULL rows (the body sees ``None``)."""
    return pa.field(name, dtype, nullable=True)


def input_schema(*fields: pa.Field) -> pa.Schema:
    """Bundle input fields; names must match the function's parameters in order."""
    return pa.schema(list(fields))


def _as_field(name: str, spec: pa.DataType | pa.Field) -> pa.Field:
    if isinstance(spec, pa.Field):
        return spec.with_name(name) if spec.name != name else spec
    return pa.field(name, spec, nullable=False)


def struct_out(**fields: pa.DataType | pa.Field) -> pa.Schema:
    """A named-struct output: the function returns a dict with these keys.

    Passed bare to ``add_columns`` (after ``.rename``) the fields expand into
    sibling columns; passed as ``{"col": application}`` they land in one struct
    column. Fields default to non-nullable; pass a ``pa.Field`` to override.
    """
    if not fields:
        raise ValueError("struct_out needs at least one field")
    return pa.schema([_as_field(name, spec) for name, spec in fields.items()])


def list_of_struct(name: str, **fields: pa.DataType | pa.Field) -> pa.Field:
    """A non-nullable ``list<item: struct{...}>`` output field (e.g. PDF pages)."""
    if not fields:
        raise ValueError("list_of_struct needs at least one struct field")
    struct = pa.struct([_as_field(n, spec) for n, spec in fields.items()])
    return pa.field(name, pa.list_(_item(struct)), nullable=False)


def output_kind(udf_def: Any) -> str:
    """``"scalar"`` or ``"named_struct"`` from a ``UdfDefinition``."""
    return str(udf_def.registration_request.signature.output.kind)


def output_fields(udf_def: Any) -> list[str]:
    """Result field names of a named-struct output (empty for a scalar)."""
    output = udf_def.registration_request.signature.output
    return [str(f.name) for f in (output.fields or ())]


def output_columns(udf_def: Any, default: str) -> list[str]:
    """Table columns a binding produces: ``[default]`` for a scalar, else the result fields."""
    fields = output_fields(udf_def)
    return fields if output_kind(udf_def) == "named_struct" and fields else [default]

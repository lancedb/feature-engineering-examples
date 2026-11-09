"""Arrow schema builders for Function inputs and outputs.

The ``@function`` decorator (``@udf`` before 0.42) infers simple types from annotations (``str``, ``int``,
``float``, ``bytes``, ``list[float]``…) but anything richer — a fixed-size
vector, a struct that expands into sibling columns, a nullable input — needs an
explicit ``input_schema`` + ``output_schema`` pair. These helpers build them
with the shapes the Function grammar accepts:

* list children must be a non-nullable field named ``item``;
* outputs are non-nullable (return a neutral value, never ``None``);
* named-struct outputs are a ``pa.Schema`` whose fields become the result fields.

:func:`blob_column` and :func:`blob_values` are the odd pair here: a Blob V2
column is both a *table* column and the way a Function declares that it wants a
reader rather than materialized bytes, so the two live together.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import pyarrow as pa
from lancedb.schema import blob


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


def blob_column(name: str) -> pa.Field:
    """A nullable Blob V2 field — a table column, and the chunker's input.

    A ``bytes`` parameter is *materialized* into the row the executor hands the
    Function, so one oversized value fails the job before the body ever runs::

        Function 'fe_examples$video_clips': resource_exhausted: single input row
        exceeds budget after compaction: rows=1, observed_bytes=619091704,
        budget_bytes=139586437

    Blob V2 keeps the payload out of the row. Annotate the parameter
    ``BlobReader`` and the packager tags it ``blob_access="reader"``: the worker
    gets a seekable reader and pulls only the ranges it reads. The column has to
    be *written* as Blob V2 as well — see :func:`blob_values`.
    """
    return blob(name, nullable=True)


def blob_values(field: pa.Field, payloads: Iterable[bytes | None]) -> pa.Array:
    """Inline ``payloads`` as a Blob V2 array for ``field``.

    Blob V2 storage is ``struct{data, uri, position, size}``. An inline value
    sets ``data`` and leaves the rest NULL; ``position`` and ``size`` name a
    range inside an external ``uri`` and must be set together or not at all.
    """
    storage = pa.array(
        [
            None
            if payload is None
            else {"data": payload, "uri": None, "position": None, "size": None}
            for payload in payloads
        ],
        type=field.type.storage_type,
    )
    return pa.ExtensionArray.from_storage(field.type, storage)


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


def decision_struct(questions_json: str) -> pa.Schema:
    """The named-struct output of a Decisions Function, from its question set.

    One field per answer value: a predicate becomes ``p_<name>`` (float64), a
    choice ``<name>`` (string) and ``<name>_confidence`` (float64), a score
    ``<name>`` and ``<name>_confidence`` (float64); ``status`` closes the struct.
    The question set is the same JSON string the Function body parses, so the
    schema and the body cannot drift (AUTHORING §3c).
    """
    fields: dict[str, pa.DataType] = {}

    def add(name: str, dtype: pa.DataType) -> None:
        if name in fields or name == "status":
            raise ValueError(f"question set defines column {name!r} twice")
        fields[name] = dtype

    for question in json.loads(questions_json):
        name, kind = question.get("name"), question.get("type")
        if not name:
            raise ValueError(
                f"every question needs a name, which names its column: {question}"
            )
        if kind == "predicate":
            add(f"p_{name}", pa.float64())
        elif kind == "choice":
            add(name, pa.string())
            add(f"{name}_confidence", pa.float64())
        elif kind == "score":
            add(name, pa.float64())
            add(f"{name}_confidence", pa.float64())
        else:
            raise ValueError(f"unknown question type {kind!r} for {name!r}")
    if not fields:
        raise ValueError("a question set needs at least one question")
    return struct_out(**fields, status=pa.string())


def output_kind(udf_def: Any) -> str:
    """``"scalar"`` or ``"named_struct"`` from a ``FunctionDefinition``."""
    return str(udf_def.registration_request.signature.output.kind)


def output_fields(udf_def: Any) -> list[str]:
    """Result field names of a named-struct output (empty for a scalar)."""
    output = udf_def.registration_request.signature.output
    return [str(f.name) for f in (output.fields or ())]


def output_columns(udf_def: Any, default: str) -> list[str]:
    """Table columns a binding produces: ``[default]`` for a scalar, else the result fields."""
    fields = output_fields(udf_def)
    return fields if output_kind(udf_def) == "named_struct" and fields else [default]

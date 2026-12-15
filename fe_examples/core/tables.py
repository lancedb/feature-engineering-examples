"""Table helpers: retried writes, paged snapshots, prefix rules, computed-column metadata."""

from __future__ import annotations

import base64
import binascii
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fe_examples.core.utils.retry import retry_io

if TYPE_CHECKING:
    from fe_examples.core.config import Config

logger = logging.getLogger(__name__)

# Shared tables that must never be dropped or written by the examples, however
# the prefix is configured.
PROTECTED_TABLES = frozenset({"fineweb_edu"})

# Field-metadata keys lancedb stamps on computed/Function columns.
META_COMPUTED = b"computed_column"
META_KIND = b"computed_column.kind"
META_EXPRESSION = b"computed_column.expression"
META_INPUTS = b"computed_column.inputs"
META_BINDING_ID = b"computed_column.function.binding_id"
# Refresh bookkeeping the server stamps on the same columns (1.17). Like the
# keys above it is server-managed: create_table refuses a field that carries it.
META_REFRESH = b"computed_refresh"
SCHEMA_META_BINDINGS = b"lancedb::function_bindings"


# --- names ------------------------------------------------------------------


def is_protected(name: str) -> bool:
    return name in PROTECTED_TABLES


def is_example_table(name: str, cfg: Config) -> bool:
    """A table this repo created: carries the prefix and is not shared."""
    return name.startswith(cfg.table_prefix) and not is_protected(name)


def example_tables(names: list[str], cfg: Config) -> tuple[list[str], list[str]]:
    """``(prefixed example tables, shared/protected tables present)``, both sorted."""
    prefixed = sorted(n for n in names if is_example_table(n, cfg))
    shared = sorted(n for n in names if is_protected(n))
    return prefixed, shared


def deletable_tables(names: list[str], cfg: Config) -> list[str]:
    """Tables the ops tools may drop: prefixed and not protected."""
    return sorted(n for n in names if is_example_table(n, cfg))


# --- existence / writes -----------------------------------------------------


def table_exists(conn: Any, name: str) -> bool:
    try:
        return name in set(conn.table_names())
    except Exception:  # noqa: BLE001 - fall back to a direct open
        try:
            conn.open_table(name)
        except Exception:  # noqa: BLE001
            return False
        return True


def clone_names(conn: Any, name: str) -> list[str]:
    """The tables the clone fallback made from ``name`` (``<name>__<column>``)."""
    prefix = f"{name}__"
    try:
        names = conn.table_names()
    except Exception:  # noqa: BLE001 - no listing, no clones to find
        return []
    return sorted(n for n in names if n.startswith(prefix) and not is_protected(n))


def write_table(
    conn: Any,
    name: str,
    batches: Iterable[pa.RecordBatch] | Iterable[pa.Table],
    *,
    overwrite: bool = True,
    retries: int = 5,
    sleep_s: float = 2.0,
) -> Any:
    """Create ``name`` from the batches' schema and append every batch, retrying writes.

    ``batches`` may be a generator: it is read one batch at a time, so a large
    input (a folder of videos) never has to sit in memory whole.

    The table is created empty and each batch goes through ``table.add``: a
    remote ``create_table`` with data is a single request the client caps at
    256 MiB (one 600 MB video is enough to hit it), while ``add`` uploads large
    data in parts. With ``overwrite`` the table is dropped first (never a
    protected one), and so are its clones (see :func:`clone_names`): copies of
    the old rows, which a re-run would otherwise keep refreshing. Without it an
    existing table receives every batch as an append.

    Each ``add`` gets lancedb's own ``retries`` rather than a retry around it:
    an add that committed but whose answer was lost would be sent again by a
    blind retry, duplicating the batch, and lancedb never replays such an
    ambiguous commit.
    """
    if is_protected(name):
        raise PermissionError(f"refusing to write shared table {name!r}")
    pending = iter(batches)
    batch = next(pending, None)
    if batch is None:
        raise ValueError("write_table needs at least one batch")
    exists = table_exists(conn, name)
    if exists and overwrite:
        logger.info("dropping existing table %s", name)
        retry_io(f"drop {name}", lambda: conn.drop_table(name), retries, sleep_s)
        exists = False
    for clone in clone_names(conn, name) if overwrite else []:
        logger.warning("dropping %s, a clone of the replaced %s", clone, name)
        retry_io(f"drop {clone}", lambda c=clone: conn.drop_table(c), retries, sleep_s)
    if exists:
        table = conn.open_table(name)
    else:
        schema = batch.schema
        table = retry_io(
            f"create {name}",
            lambda: conn.create_table(name, schema=schema),
            retries,
            sleep_s,
        )
    written = 0
    while batch is not None:
        table.add(batch, retries=retries)
        written += 1
        batch = None  # let it go before the next one is read
        batch = next(pending, None)
    logger.info("wrote %s (%d batches)", name, written)
    return table


def snapshot_table(
    conn: Any,
    src_name: str,
    dst_name: str,
    *,
    columns: list[str] | None = None,
    where: str | None = None,
    limit: int | None = None,
    page_size: int = 1000,
    overwrite: bool = True,
    retries: int = 5,
    sleep_s: float = 2.0,
) -> Any:
    """Copy rows of ``src_name`` into a new plain table ``dst_name``.

    Pages through the query builder (``RemoteTable.to_arrow`` is not supported)
    and writes with :func:`write_table`. Used to sample a large shared table,
    to turn a Function output into a plain input (Function → Function chaining
    is not allowed), and as the fallback when a table refuses a second binding.
    """
    if dst_name == src_name:
        raise ValueError("snapshot destination must differ from the source")
    if is_protected(dst_name):
        raise PermissionError(f"refusing to overwrite shared table {dst_name!r}")
    src = conn.open_table(src_name)
    cols = columns or list(src.schema.names)
    missing = [c for c in cols if c not in src.schema.names]
    if missing:
        raise ValueError(f"{src_name!r} has no column {', '.join(missing)}")
    schema = pa.schema([plain_field(src.schema.field(c)) for c in cols])
    batches: list[pa.RecordBatch] = []
    offset = 0
    total = 0
    while True:
        want = page_size if limit is None else min(page_size, limit - total)
        if want <= 0:
            break
        q = src.search().select(cols)
        if where:
            q = q.where(where)
        rows = q.limit(want).offset(offset).to_list()
        if not rows:
            break
        # The source's own types: re-inferred, list<float32> comes back as
        # list<double> and an all-NULL page as null, which a Function bound to
        # the copy would refuse.
        batches.append(pa.RecordBatch.from_pylist(rows, schema=schema))
        total += len(rows)
        offset += len(rows)
        if len(rows) < want:
            break
    if not batches:
        raise RuntimeError(
            f"snapshot of {src_name!r} selected no rows (where={where!r})"
        )
    logger.info(
        "snapshot %s -> %s: %d rows, %d columns", src_name, dst_name, total, len(cols)
    )
    return write_table(
        conn, dst_name, batches, overwrite=overwrite, retries=retries, sleep_s=sleep_s
    )


# --- computed-column metadata -----------------------------------------------


def plain_field(field: pa.Field) -> pa.Field:
    """``field`` without the metadata that marks it a computed column.

    A snapshot copies values, not bindings: the copy's columns are plain.
    """
    meta = {
        k: v
        for k, v in (field.metadata or {}).items()
        if not k.startswith((META_COMPUTED, META_REFRESH))
    }
    return field.with_metadata(meta) if meta else field.remove_metadata()


@dataclass(frozen=True)
class ComputedColumn:
    name: str
    kind: str  # "sql" | "function" | "unknown"
    expression: str | None = None
    inputs: tuple[str, ...] = ()
    function_ref: str | None = None  # "name@version" when resolvable

    def describe(self) -> str:
        if self.kind == "function":
            return f"function {self.function_ref or '?'}"
        if self.kind == "sql":
            return f"sql {self.expression or '?'}"
        return self.kind


def _decode(value: object) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _binding_refs(schema: pa.Schema) -> dict[str, str]:
    """``binding_id -> name@version`` from the schema-level bindings metadata, best effort."""
    meta = schema.metadata or {}
    raw = meta.get(SCHEMA_META_BINDINGS)
    if not raw:
        return {}
    try:
        parsed = json.loads(_decode(raw))
    except (ValueError, TypeError):
        return {}
    refs: dict[str, str] = {}
    entries = parsed.get("bindings", parsed) if isinstance(parsed, dict) else parsed
    items = entries.items() if isinstance(entries, dict) else enumerate(entries or [])
    for key, entry in items:
        if not isinstance(entry, dict):
            continue
        bid = str(entry.get("binding_id") or entry.get("id") or key)
        fn = entry.get("function") or entry
        name = fn.get("name") if isinstance(fn, dict) else None
        version = fn.get("version") if isinstance(fn, dict) else None
        if name:
            refs[bid] = f"{name}@{version}" if version else str(name)
    return refs


def _binding_entry(schema: pa.Schema, column: str) -> dict[str, Any] | None:
    """The schema-level bindings entry whose outputs include ``column``, or ``None``."""
    meta = schema.metadata or {}
    raw = meta.get(SCHEMA_META_BINDINGS)
    if not raw:
        return None
    try:
        parsed = json.loads(_decode(raw))
    except (ValueError, TypeError):
        return None
    entries = parsed.get("bindings", parsed) if isinstance(parsed, dict) else parsed
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        outputs = entry.get("outputs") or []
        names = {
            o.get("output_name")
            for o in outputs
            if isinstance(o, dict) and o.get("output_name")
        }
        if column in names:
            return entry
    return None


def bound_function(schema: pa.Schema, column: str) -> str | None:
    """``name@version`` of the Function bound to ``column``, or ``None``.

    Reads the schema-level bindings metadata, which records the exact version
    each output column was bound to. Best effort: an unreadable or absent
    binding returns ``None`` rather than raising, since every caller treats
    this as a diagnostic.
    """
    entry = _binding_entry(schema, column)
    fn = (entry or {}).get("function") or {}
    name = fn.get("name") if isinstance(fn, dict) else None
    version = fn.get("version") if isinstance(fn, dict) else None
    if name:
        return f"{name}@{version}" if version is not None else str(name)
    return None


def bound_initialization(schema: pa.Schema, column: str) -> dict[str, Any] | None:
    """The initialization values set on the binding that fills ``column``.

    Only the values that were set: an omitted one is stored as NULL and the
    Function's own default applies. ``{}`` for a binding made with none;
    ``None`` when ``column`` has no readable binding (best effort, like
    :func:`bound_function`).
    """
    entry = _binding_entry(schema, column)
    if entry is None:
        return None
    raw = entry.get("initialization")
    if not raw:
        return {}
    try:
        reader = pa.ipc.open_stream(base64.b64decode(raw))
        rows = reader.read_all().to_pylist()
    except (binascii.Error, ValueError, pa.ArrowException):
        return None
    return {k: v for k, v in (rows[0] if rows else {}).items() if v is not None}


def computed_columns(schema: pa.Schema) -> dict[str, ComputedColumn]:
    """Computed/Function columns declared in ``schema``, keyed by column name."""
    out: dict[str, ComputedColumn] = {}
    refs = _binding_refs(schema)
    for f in schema:
        meta = f.metadata or {}
        if _decode(meta.get(META_COMPUTED, b"")) != "true":
            continue
        kind = _decode(meta.get(META_KIND, b"unknown")) or "unknown"
        inputs: tuple[str, ...] = ()
        raw_inputs = meta.get(META_INPUTS)
        if raw_inputs:
            try:
                inputs = tuple(str(x) for x in json.loads(_decode(raw_inputs)))
            except (ValueError, TypeError):
                inputs = ()
        binding = meta.get(META_BINDING_ID)
        out[f.name] = ComputedColumn(
            name=f.name,
            kind=kind,
            expression=_decode(meta[META_EXPRESSION])
            if META_EXPRESSION in meta
            else None,
            inputs=inputs,
            function_ref=refs.get(_decode(binding)) if binding else None,
        )
    return out


def schema_lines(
    schema: pa.Schema, computed: dict[str, ComputedColumn] | None = None
) -> list[str]:
    """``name: type`` per field, suffixed ``← function x@v`` / ``← sql expr`` when computed."""
    computed = computed if computed is not None else computed_columns(schema)
    lines = []
    for f in schema:
        line = f"{f.name}: {f.type}"
        if f.name in computed:
            line = f"ƒ {line}  ← {computed[f.name].describe()}"
        lines.append(line)
    return lines


def base_columns(schema: pa.Schema) -> list[str]:
    """Column names that are not computed/Function outputs (safe to snapshot as inputs)."""
    computed = computed_columns(schema)
    return [f.name for f in schema if f.name not in computed]


@dataclass
class TableSummary:
    name: str
    rows: int
    version: int | None = None
    n_versions: int | None = None
    computed: dict[str, ComputedColumn] = field(default_factory=dict)

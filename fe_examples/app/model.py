"""Pure helpers for the Streamlit app: argv, table names, cell and media rendering.

No Streamlit import, so everything here is unit-testable without a running app
(the same split as :mod:`fe_examples.tui.forms`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pyarrow as pa

from fe_examples.core.common import format_cell
from fe_examples.core.spec import Example, Step
from fe_examples.core.tables import ComputedColumn

# Step params whose default names a table the step reads or writes. Their
# prefixed values are the tables an example page shows.
TABLE_PARAMS = ("source_table", "table_name", "clips_table")

# The worker sample rate of every audio Function in the repo (tts.py,
# whisper.py). A waveform column carries no rate of its own.
AUDIO_SAMPLE_RATE = 16000
# A float list shorter than this is a feature, not a waveform (0.1 s at 16 kHz).
_MIN_AUDIO_SAMPLES = 1600

# Id-like columns, most specific first: the caption under a gallery image.
ID_COLUMNS = (
    "image_id",
    "chunk_id",
    "video_id",
    "doc_id",
    "product_id",
    "id",
)
# Columns worth printing under a gallery image after its id.
LABEL_COLUMNS = ("caption", "label", "title", "transcript")

GPU_CHOICES: dict[str, str] = {
    "default": "config default",
    "gpu": "--gpu (GPU worker)",
    "no-gpu": "--no-gpu (CPU worker)",
}

# Image signatures: PNG, JPEG, GIF, WebP (RIFF....WEBP), BMP.
_IMAGE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM")


# --- running ---------------------------------------------------------------


def common_argv(config: str = "", db_uri: str = "", log_level: str = "") -> list[str]:
    """The connection controls as CLI arguments (``--config/--db-uri/--log-level``)."""
    argv: list[str] = []
    if config.strip():
        argv += ["--config", config.strip()]
    if db_uri.strip():
        argv += ["--db-uri", db_uri.strip()]
    if log_level.strip():
        argv += ["--log-level", log_level.strip()]
    return argv


def build_argv(
    step: Step,
    values: Mapping[str, Any],
    *,
    gpu: str = "default",
    common: Sequence[str] = (),
) -> list[str]:
    """Translate form values into the step CLI's arguments.

    Mirrors the TUI's ``_build_argv``: a bool becomes ``--flag``/``--no-flag``;
    anything else is passed as text, and a blank value is left out so the CLI
    default applies. ``gpu`` is ``default``, ``gpu`` or ``no-gpu``.
    """
    argv = list(common)
    if step.gpu and gpu in ("gpu", "no-gpu"):
        argv.append(f"--{gpu}")
    for param in step.params:
        if param.name not in values:
            continue
        value = values[param.name]
        if param.type is bool:
            flag = param.name.replace("_", "-")
            argv.append(f"--{flag}" if value else f"--no-{flag}")
            continue
        text = "" if value is None else str(value).strip()
        if text:
            argv += [param.cli_flag, text]
    return argv


def shell_line(script: str, argv: Sequence[str]) -> str:
    """``uv run <script> <argv>`` with arguments quoted for copy-paste."""
    import shlex

    return " ".join(["uv", "run", script, *(shlex.quote(a) for a in argv)])


def step_run_key(example: Example, step: Step) -> str:
    return f"step:{example.name}:{step.key}"


def tool_run_key(name: str) -> str:
    return f"tool:{name}"


# --- tables ----------------------------------------------------------------


def example_table_names(example: Example, prefix: str) -> list[str]:
    """The prefixed tables an example's steps read or write, in pipeline order.

    Taken from the defaults of ``table_name``/``source_table``/``clips_table``,
    so an example page lists exactly the tables its steps would touch when run
    with their defaults. Shared tables (``fineweb_edu``) are never prefixed by
    the steps and so never appear here.
    """
    names: list[str] = []
    for step in example.steps:
        for param in step.params:
            if param.name in TABLE_PARAMS and isinstance(param.default, str):
                name = f"{prefix}{param.default}"
                if param.default and name not in names:
                    names.append(name)
    return names


def is_blob_field(field: pa.Field) -> bool:
    """A Blob V2 column: reading it pulls the whole payload, so it is opt-in."""
    if "blob" in str(field.type).lower():
        return True
    meta = field.metadata or {}
    return any(b"blob" in key for key in meta)


def default_columns(schema: pa.Schema) -> list[str]:
    """Every column except Blob V2 payloads (videos), in schema order."""
    return [f.name for f in schema if not is_blob_field(f)]


def _is_float_list(t: pa.DataType) -> bool:
    return (pa.types.is_list(t) or pa.types.is_large_list(t)) and pa.types.is_floating(
        t.value_type
    )


def vector_columns(schema: pa.Schema) -> list[str]:
    """Fixed-size float list columns: embeddings a similarity search can use."""
    return [
        f.name
        for f in schema
        if pa.types.is_fixed_size_list(f.type)
        and pa.types.is_floating(f.type.value_type)
    ]


def looks_like_image(value: Any) -> bool:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        return False
    head = bytes(value[:12])
    if head.startswith(_IMAGE_MAGIC):
        return True
    return head[:4] == b"RIFF" and head[8:12] == b"WEBP"


def _first_value(rows: Iterable[Mapping[str, Any]], column: str) -> Any:
    for row in rows:
        value = row.get(column)
        if value is not None:
            return value
    return None


def image_columns(
    columns: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Columns whose first non-null value is an encoded image (PNG/JPEG/…)."""
    return [c for c in columns if looks_like_image(_first_value(rows, c))]


def audio_columns(
    schema: pa.Schema, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Variable-length float lists long enough to be a waveform."""
    out = []
    for name in columns:
        if name not in schema.names or not _is_float_list(schema.field(name).type):
            continue
        value = _first_value(rows, name)
        if isinstance(value, (list, tuple)) and len(value) >= _MIN_AUDIO_SAMPLES:
            out.append(name)
    return out


def caption_for(row: Mapping[str, Any], columns: Sequence[str]) -> str:
    """``image_id · label`` for a gallery tile, from whichever columns exist."""
    parts = []
    for name in (*ID_COLUMNS, *LABEL_COLUMNS):
        if name in columns and row.get(name) is not None:
            parts.append(format_cell(row[name]))
            if len(parts) == 2:
                break
    return " · ".join(parts)


def column_header(name: str, computed: Mapping[str, ComputedColumn]) -> str:
    """``ƒ name`` for a computed/Function column, as the TUI marks them."""
    return f"ƒ {name}" if name in computed else name


def display_rows(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    computed: Mapping[str, ComputedColumn],
) -> list[dict[str, str]]:
    """Rows as display strings (``format_cell``) under ``ƒ``-marked headers."""
    headers = [column_header(c, computed) for c in columns]
    return [
        {h: format_cell(row.get(c)) for h, c in zip(headers, columns, strict=True)}
        for row in rows
    ]


def vector_summary(value: Sequence[float]) -> str:
    """``384 floats · ‖v‖ 1.000 · min -0.21 · max 0.19``."""
    values = [float(x) for x in value]
    if not values:
        return "0 floats"
    norm = math.sqrt(sum(x * x for x in values))
    return (
        f"{len(values)} floats · ‖v‖ {norm:.3f} · "
        f"min {min(values):.3g} · max {max(values):.3g}"
    )


def detail_text(value: Any) -> str:
    """The complete, untruncated rendering of one cell (as the TUI's detail pane)."""
    if value is None:
        return "(null)"
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    return str(value)


@dataclass(frozen=True)
class SchemaRow:
    column: str
    type: str
    computed: str  # "" | "sql" | "function" | ...
    source: str  # the SQL expression or the bound Function, when computed


def schema_rows(
    schema: pa.Schema, computed: Mapping[str, ComputedColumn]
) -> list[SchemaRow]:
    out = []
    for f in schema:
        cc = computed.get(f.name)
        if cc is None:
            out.append(SchemaRow(f.name, str(f.type), "", ""))
            continue
        source = (
            cc.function_ref or "?" if cc.kind == "function" else cc.expression or ""
        )
        out.append(SchemaRow(f.name, str(f.type), cc.kind, source))
    return out


def fill_groups(
    columns: Sequence[str], computed: Mapping[str, ComputedColumn]
) -> list[tuple[list[str], ComputedColumn]]:
    """Group computed columns that one refresh fills together.

    The fields of a struct Function's output are bound once and filled by one
    job, so counting NULLs in the first of them answers for all. SQL columns
    and Functions whose binding cannot be resolved stand alone.
    """
    groups: list[tuple[list[str], ComputedColumn]] = []
    by_ref: dict[str, int] = {}
    for name in columns:
        cc = computed.get(name)
        if cc is None:
            continue
        ref = cc.function_ref if cc.kind == "function" else None
        if ref and ref in by_ref:
            groups[by_ref[ref]][0].append(name)
            continue
        if ref:
            by_ref[ref] = len(groups)
        groups.append(([name], cc))
    return groups


def group_label(columns: Sequence[str], limit: int = 3) -> str:
    shown = ", ".join(columns[:limit])
    more = len(columns) - limit
    return f"{shown} +{more} more" if more > 0 else shown


# --- stats --------------------------------------------------------------------


def fill_fraction(rows: int, groups: Sequence[Any]) -> float | None:
    """Share of computed cells filled across ``groups`` (``.filled`` each).

    ``None`` when there is nothing to fill: no computed columns, no rows, or no
    group could be counted.
    """
    counted = [g.filled for g in groups if g.filled is not None]
    if not rows or not counted:
        return None
    return sum(counted) / (rows * len(counted))


def fill_state(rows: int, groups: Sequence[Any]) -> str:
    """``empty`` / ``no ƒ columns`` / ``filled`` / ``filling`` / ``unknown``."""
    if not rows:
        return "empty"
    if not groups:
        return "no ƒ columns"
    fraction = fill_fraction(rows, groups)
    if fraction is None:
        return "unknown"
    return "filled" if fraction >= 1.0 else "filling"


def vector_norms(rows: Sequence[Mapping[str, Any]], column: str) -> dict[str, Any]:
    """Dimension and L2 norms of the filled ``column`` values in ``rows``."""
    vectors = [r[column] for r in rows if r.get(column) is not None]
    norms = [math.sqrt(sum(float(x) * float(x) for x in v)) for v in vectors]
    return {
        "column": column,
        "dim": len(vectors[0]) if vectors else None,
        "sampled": len(norms),
        "‖v‖ min": min(norms) if norms else None,
        "‖v‖ avg": sum(norms) / len(norms) if norms else None,
        "‖v‖ max": max(norms) if norms else None,
    }


# --- navigation --------------------------------------------------------------


@dataclass(frozen=True)
class NavEntry:
    """Where an example sits in the app's navigation, and what it is called there."""

    section: str
    label: str
    url: str
    icon: str


# The registry titles stay descriptive — the TUI, the CLI help and each page's
# subtitle use them — but a menu needs short names that read as a list. Order
# within a section is the order here: the learning path (FineWeb-Edu first: it
# is the source table the OpenAI steps read).
EXAMPLE_NAV: dict[str, NavEntry] = {
    "fineweb": NavEntry("Text", "FineWeb-Edu", "fineweb", ":material/article:"),
    "text": NavEntry("Text", "Product search", "products", ":material/manage_search:"),
    "openai": NavEntry("Text", "OpenAI", "openai", ":material/auto_awesome:"),
    "images": NavEntry("Media", "Images", "images", ":material/image:"),
    "pdf": NavEntry("Media", "PDFs", "pdfs", ":material/picture_as_pdf:"),
    "audio": NavEntry("Media", "Audio", "audio", ":material/graphic_eq:"),
    "video": NavEntry("Media", "Video", "video", ":material/movie:"),
}
SECTIONS = ("Text", "Media")
# Registered examples the app leaves out. They keep their CLIs and TUI forms.
HIDDEN_EXAMPLES = frozenset({"debugging"})
# Where an example missing from EXAMPLE_NAV lands, under its registry title.
OTHER_SECTION = "More"


def nav_entry(example: Example) -> NavEntry:
    return EXAMPLE_NAV.get(example.name) or NavEntry(
        OTHER_SECTION, example.title, example.name, ":material/science:"
    )


def example_sections(
    examples: Iterable[Example],
) -> list[tuple[str, list[tuple[Example, NavEntry]]]]:
    """Examples grouped by nav section, sections and members in menu order.

    ``HIDDEN_EXAMPLES`` are left out.
    """
    order = {name: i for i, name in enumerate(EXAMPLE_NAV)}
    groups: dict[str, list[tuple[Example, NavEntry]]] = {}
    for ex in sorted(examples, key=lambda e: order.get(e.name, len(order))):
        if ex.name in HIDDEN_EXAMPLES:
            continue
        entry = nav_entry(ex)
        groups.setdefault(entry.section, []).append((ex, entry))
    named = [s for s in SECTIONS if s in groups]
    return [(s, groups[s]) for s in [*named, *(s for s in groups if s not in SECTIONS)]]


def step_tab_label(index: int, step: Step) -> str:
    """``2 · image-info``: the step's CLI name, which is also its ``uv run`` command."""
    return f"{index} · {step.key}"

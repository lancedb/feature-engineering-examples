"""Pure helpers for the Streamlit app: argv, table names, cell and media rendering.

No Streamlit import, so everything here is unit-testable without a running app.
"""

from __future__ import annotations

import base64
import functools
import io
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa

from fe_examples.core.common import format_cell
from fe_examples.core.spec import Example, Param, Step
from fe_examples.core.tables import ComputedColumn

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

GPU_CHOICES = ("default", "gpu", "no-gpu")

# Image signatures: PNG, JPEG, GIF, WebP (RIFF....WEBP), BMP.
_IMAGE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM")


# --- running ---------------------------------------------------------------


def initial_text(param: Param) -> str:
    """Initial text for a str/int/float field (empty when the default is None)."""
    if param.default is None:
        return ""
    return str(param.default)


def gpu_choices(default_gpu: bool) -> dict[str, str]:
    """The worker control's options, the default spelled out from the config."""
    return {
        "default": f"Default ({'GPU' if default_gpu else 'CPU'})",
        "gpu": "GPU",
        "no-gpu": "CPU",
    }


# A field's label when the parameter name does not read well capitalized.
FIELD_LABELS: dict[str, str] = {
    "num_images": "Number of images",
    "dim": "Dimensions",
    "search_demo": "Run search demo",
    "query_text": "Search query",
    "pdf_dir": "PDF directory",
    "video_dir": "Video directory",
    "out_dir": "Output directory",
    "chunk_size": "Chunk size (characters)",
    "chunk_overlap": "Chunk overlap (characters)",
    "clip_seconds": "Clip length (seconds)",
    "max_clips": "Max clips per video",
    "materialized": "Materialized view",
    "snapshot": "Snapshot first if missing",
    "models": "Models to check",
    "reset": "Reset the copy",
    "max_concurrency": "Max concurrent requests",
    "tpm": "Tokens per minute",
    "rpm": "Requests per minute",
    "run_json": "Run file",
    "limit": "Max rows",
}
_ACRONYMS = {
    "id": "ID",
    "pdf": "PDF",
    "json": "JSON",
    "url": "URL",
    "gpu": "GPU",
    "sql": "SQL",
}


def field_label(param: Param) -> str:
    """``model_id`` → ``Model ID``: a parameter's name as a form label."""
    if param.name in FIELD_LABELS:
        return FIELD_LABELS[param.name]
    words = [_ACRONYMS.get(w, w) for w in param.name.split("_")]
    first = words[0] if words[0].isupper() else words[0].capitalize()
    return " ".join([first, *words[1:]])


# "(blank = ViT-B-32)", "empty = three synthetic docs", "Blank = the first…".
_BLANK_RE = re.compile(r"\b(?:blank|empty) = ([^).;]+)", re.IGNORECASE)
# "(0 = 384, MiniLM's)", "(0 = the default, 50)", "(0 = all)".
_ZERO_RE = re.compile(r"\(0 = (?:the default, )?([^);]+)")


def text_placeholder(param: Param) -> str:
    """What a blank text field means, from the help text's ``blank = …``."""
    match = _BLANK_RE.search(param.help or "")
    if not match:
        return "Default"
    text = match.group(1).strip()
    return text.removeprefix("the ").strip() or "Default"


def zero_placeholder(param: Param) -> str | None:
    """For a number whose 0 means "the default": what that default is.

    ``None`` when 0 is an ordinary value. The field then starts blank with this
    as its placeholder; a blank field is left off the command line, so the
    step's own default (0) applies.
    """
    if param.type not in (int, float) or param.default not in (0, 0.0):
        return None
    match = _ZERO_RE.search(param.help or "")
    if not match:
        return None
    text = match.group(1).strip()
    head = text.split(",")[0].strip()
    if re.fullmatch(r"[\d.,]+|all", head):
        return head
    return "auto"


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

    A bool becomes ``--flag``/``--no-flag``;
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

    Taken from each step's ``tables``, so an example page lists exactly the
    tables its steps touch. Shared tables (``fineweb_edu``) are never prefixed
    by the steps and so never appear here.
    """
    names: list[str] = []
    for step in example.steps:
        for table in step.tables:
            name = f"{prefix}{table}"
            if name not in names:
                names.append(name)
    return names


def table_sources(example: Example, examples: Iterable[Example]) -> dict[str, str]:
    """Tables ``example`` reads that another example creates, by that example's label.

    A table belongs to the example whose first step lists it: that step creates
    it. The OpenAI steps copy ``fineweb_sample`` and ``products``, so those two
    are its inputs, not tables it creates.
    """
    sources: dict[str, str] = {}
    for step in example.steps:
        for table in step.tables:
            for other in examples:
                if other.name == example.name or not other.steps:
                    continue
                if table in other.steps[0].tables:
                    sources.setdefault(table, nav_entry(other).label)
    return sources


def view_tables(examples: Iterable[Example]) -> set[str]:
    """Tables (unprefixed) that a step creates as a view."""
    return {v for e in examples for s in e.steps for v in s.views}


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


@functools.lru_cache(maxsize=512)
def thumbnail_data_url(data: bytes, size: int = 96) -> str:
    """A small JPEG of an encoded image as a ``data:`` URL, for a grid cell.

    A grid of full PNGs would send megabytes to the browser per page of rows.
    """
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        img.thumbnail((size, size))
        out = io.BytesIO()
        img.convert("RGB").save(out, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def column_header(name: str, computed: Mapping[str, ComputedColumn]) -> str:
    """``ƒ name`` for a computed/Function column."""
    return f"ƒ {name}" if name in computed else name


def display_rows(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    computed: Mapping[str, ComputedColumn],
    images: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Rows as display strings (``format_cell``) under ``ƒ``-marked headers.

    Columns in ``images`` become thumbnail ``data:`` URLs for an image column.
    """
    headers = [column_header(c, computed) for c in columns]

    def cell(row: Mapping[str, Any], column: str) -> str:
        value = row.get(column)
        if column in images and looks_like_image(value):
            try:
                return thumbnail_data_url(bytes(value))
            except Exception:  # noqa: BLE001 - an undecodable image: show its size
                pass
        return format_cell(value)

    return [
        {h: cell(row, c) for h, c in zip(headers, columns, strict=True)} for row in rows
    ]


def plural(n: int, word: str, many: str | None = None) -> str:
    """``1 run`` / ``3 runs``."""
    return f"{n:,} {word if n == 1 else (many or word + 's')}"


def humanize(value: str) -> str:
    """``function_refresh`` → ``Function refresh``, ``sql`` → ``SQL``."""
    words = [_ACRONYMS.get(w, w) for w in str(value).strip().split("_") if w]
    text = " ".join(words)
    return text[:1].upper() + text[1:]


def short_timestamp(text: str) -> str:
    """An ISO timestamp as ``2026-10-28 17:48:46`` in UTC (as the Jobs page shows)."""
    try:
        moment = datetime.fromisoformat(str(text))
    except ValueError:
        return str(text)
    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC)
    return moment.strftime("%Y-%m-%d %H:%M:%S")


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
    """The complete, untruncated rendering of one cell."""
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


def fill_state(rows: int, groups: Sequence[Any], *, view: bool = False) -> str:
    """``empty`` / ``view`` / ``no ƒ columns`` / ``filled`` / ``filling`` / ``unknown``.

    A view's columns come from its SELECT, so it has no ƒ columns to fill.
    """
    if not rows:
        return "empty"
    if not groups:
        return "view" if view else "no ƒ columns"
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


# The registry titles stay descriptive — the CLI help and each page's subtitle
# use them — but a menu needs short names that read as a list. Order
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
# Registered examples the app leaves out. They keep their CLIs.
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
    """``3 - Embed``: the step's number in its example and its short name."""
    return f"{index} - {step.short}"


def run_label(example: Example, step: Step) -> str:
    """``Images · 3 - Embed``: a step run, as the run lists show it."""
    index = example.steps.index(step) + 1
    return f"{nav_entry(example).label} · {step_tab_label(index, step)}"


def tool_label(name: str) -> str:
    """``cleanup`` → ``Cleanup``: an ops tool run, as the run lists show it."""
    return name.replace("-", " ").capitalize()


def log_filename(run_id: int, label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", label).strip("-").lower()
    return f"run-{run_id}-{slug}.log"


def step_reference(example: Example, key: str, examples: Iterable[Example]) -> str:
    """``step 2 (Synthesize)``, or ``FineWeb-Edu step 1 (Sample data)`` for a
    step of another example. The key itself when no example has that step."""
    for owner in [example, *(e for e in examples if e.name != example.name)]:
        for i, step in enumerate(owner.steps, 1):
            if step.key != key:
                continue
            ref = f"step {i} ({step.short})"
            if owner.name != example.name:
                ref = f"{nav_entry(owner).label} {ref}"
            return ref
    return key


def ui_text(
    text: str,
    example: Example,
    examples: Sequence[Example],
    step: Step | None = None,
) -> str:
    """Spec text as the app shows it: names a person sees, not CLI names.

    A step's descriptions and help are shared with its CLI, so they mention
    step commands (``synthesize-audio``) and options (``--reset``). In the app
    a step command becomes its number and label, and an option of ``step``
    becomes its form field's label. Only hyphenated step keys are replaced:
    ``embed`` or ``caption`` in prose is usually a column, not a step.
    """
    if step is not None:
        for param in step.params:
            flag = re.escape(param.name.replace("_", "-"))
            label = field_label(param)
            # A whole code span (`--reset`) or bare text (needs --reset); a
            # flag inside a longer span (`--fail-every 0`) is left alone.
            text = re.sub(
                rf"`--(no-)?{flag}`|(?<![`\w-])--(no-)?{flag}(?![`\w-])",
                lambda m, label=label: (
                    f"**{label}**" + (" off" if m.group(1) or m.group(2) else "")
                ),
                text,
            )
    keys = sorted(
        {s.key for e in examples for s in e.steps if "-" in s.key}
        | {s.key for s in example.steps if "-" in s.key},
        key=len,
        reverse=True,
    )
    for key in keys:
        k = re.escape(key)
        pattern = rf"`{k}`|(?<![`\w-]){k}(?![`\w-])"
        if re.search(pattern, text):
            ref = step_reference(example, key, examples)
            text = re.sub(pattern, lambda _m, ref=ref: ref, text)
    return text


def requires_text(example: Example, step: Step, examples: Sequence[Example]) -> str:
    """``Run step 1 (Ingest images) first.``: a step's prerequisite, as a sentence."""
    text = ui_text(step.requires, example, examples).strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.endswith(".") else f"{text}."

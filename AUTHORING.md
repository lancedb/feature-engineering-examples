# Authoring steps, Functions and params

How to add a step, a Function, or a whole example. Read
[`CLI_ARCHITECTURE.md`](CLI_ARCHITECTURE.md) first if the generated CLIs are new
to you.

## 1. Mental model

```
Example  (one modality, e.g. images)
 └── Step  (one CLI + one TUI form: key, title, description, run, params, gpu, requires)
      └── Param  (name, type, default, help → --kebab-case option / form field)
```

A step's `run(cfg, *, ...)` does the work. Feature steps call exactly one of two
helpers in [`fe_examples/core/refresh.py`](fe_examples/core/refresh.py):

- `add_computed_columns(conn=, table_name=, exprs={col: sql}, timeout=)` — SQL
  expression columns.
- `add_function_column(conn=, cfg=, table_name=, udf_def=, inputs={param: column},
  output=<col | {field: col}>, computed_first=..., ...)` — a registered Function.

Both are incremental and safe to re-run.

## 2. Where things live

| Thing | Path |
|---|---|
| Spec types, CLI generation | `fe_examples/core/spec.py` |
| Function packaging + catalog reuse | `fe_examples/core/functions.py` |
| Arrow schema builders | `fe_examples/core/types.py` |
| Refresh flow | `fe_examples/core/refresh.py` |
| 1 → N views (chunking) | `fe_examples/core/views.py` |
| Table writes / snapshots / prefix rules | `fe_examples/core/tables.py` |
| Worker pip pins | `fe_examples/core/package_specs.py` |
| Example registry | `fe_examples/examples/__init__.py` |
| Generated commands | `fe_examples/examples/cli.py` (automatic) + `[project.scripts]` in `pyproject.toml` |
| Shared model Functions | `fe_examples/examples/_shared/` |

## 3. The Function recipe

FEv2 ships a Function as **source text**. `lancedb.functions.udf` reads the
function's source, re-emits imports of installed modules, inlines referenced
module globals that are literals, and rejects everything else. That gives one
shape every Function in this repo follows:

```python
# fe_examples/examples/<example>/<name>.py
from __future__ import annotations

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import pip_list
from fe_examples.core.types import input_schema, nullable_input, vector

MODEL_ID = "org/model"  # literal constants: inlined into the artifact
DIM = 384
_MODEL = None  # per-worker cache; must start as None


def my_embedding(text: str) -> list[float]:
    """One row in, one value out. Everything it needs is inside."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer  # import inside

        _MODEL = SentenceTransformer(MODEL_ID)
    if text is None or not text.strip():
        return [0.0] * DIM  # NULL input → neutral non-null output
    return [float(x) for x in _MODEL.encode(text, normalize_embeddings=True)]


def build_my_embedding_udf(cfg, *, gpu=None, model_id=""):
    overrides = {"MODEL_ID": model_id} if model_id else {}
    return package_udf(
        my_embedding,
        cfg=cfg,
        name="my_embedding",  # → fe_examples.my_embedding
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=vector("embedding", DIM),
        pip=pip_list("torch", "sentence-transformers", "numpy"),
        gpu=gpu,  # None → cfg.gpu
        globals_override=overrides,  # inlined, then restored
    )
```

Rules (the packager raises at build time if you break them; `package_udf` adds
friendlier messages for the common ones):

1. **Plain module-level `def`.** No closures, lambdas, `functools.partial`,
   decorators other than `@udf`, `*args`/`**kwargs`, or parameter defaults.
   *(lancedb 0.41 also accepts a module-level **class** — `__init__` once,
   `__call__` per row or batch, optional `close()` — and a batch `def` whose
   parameters are `pa.Array`, or which takes one `pa.RecordBatch`. Nothing in
   this repo uses either yet; see §7.)*
2. **Everything inside the body.** Imports and helper functions live in the body.
   Modules from this package are not installed on the worker.
   *(0.41's `udf(code=[module, ...])` ships real modules with the Function.
   Unused here so far; see §7.)*
3. **Module globals are literals or `None`.** `MODEL_ID = "..."`, `DIM = 384`,
   `_MODEL = None`. A dict, list, or loaded model at module scope is rejected.
   `globals_override` rebinds these before packaging, so a `--model-id` flag is a
   new content-addressed version with the literal baked in.
   *(0.41's initialization fields are the better tool for a per-binding constant:
   one Function version, many bindings, no source rewriting. See §7.)*
4. **Outputs are non-nullable.** Return a neutral value for NULL/garbage input
   (`0`, `""`, `[]`, zero vector, empty struct). A raise fails the whole refresh job.
5. **Declare nullable inputs.** A bare `text: str` hint is a non-nullable input;
   use `input_schema=input_schema(nullable_input(...))` so NULL rows reach the body
   as `None`.
6. **Type hints or explicit schemas.** Hints cover `bool/int/float/str/bytes/date/list[T]`.
   Anything else — a fixed-size vector, a struct, `list<struct>`, `float32` —
   needs `input_schema` **and** `output_schema` together (names must match the
   parameters, in order). Builders: `vector`, `float_list`, `struct_out`,
   `list_of_struct`. `bytes` is Arrow `binary` (not `large_binary`).
7. **`python_version` is pinned by config** (3.12); never rely on the default,
   which is the client's interpreter.
8. **pip XOR conda.** `pip=pip_list(...)` uses the pins in `package_specs.py`;
   `conda=["ffmpeg"], conda_channels=["conda-forge"]` for system packages.
9. **Model caching** is the `_MODEL = None` + `global _MODEL` idiom. State lives
   for the worker process; do not rely on it across fragments.
   *(A class Function's `__init__` is the cleaner form of this on 0.41: an
   instance serves many batches of one binding, though state is still not
   shared across instances or workers. See §7.)*

### Struct outputs

`output_schema=struct_out(a=pa.int64(), b=pa.string())` and return a dict.
In the step, `output={"a": "col_a", "b": "col_b"}` expands the struct into
sibling columns (one atomic binding), while `output="stats"` keeps one struct
column.

### Testing a Function offline

```python
def test_body():  # call the plain def with real data
    assert image_info(png_bytes)["width"] == 64
    assert image_info(None) == {"file_size": 0, "width": 0, "height": 0, "mode": ""}


def test_packaging(cfg):  # the real packager validates the shape
    d = build_image_info_udf(cfg)
    assert d.registration_request.signature.output.kind == "named_struct"
    src = base64.b64decode(d.registration_request.artifact.content.data).decode()
    ns = {}
    exec(compile(src, "<udf>", "exec"), ns)  # as a worker would
    assert ns["image_info"](png_bytes)["width"] == 64
```

## 4. The step recipe

```python
# fe_examples/examples/<example>/<step>.py
def run(
    cfg: Config,
    *,
    table_name: str = "images",
    input_column: str = "image",
    register_timeout_min: int = 30,
    refresh_timeout_min: int = 60,
    poll_s: float = 5.0,
) -> None:
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(table_name),
        udf_def=build_image_info_udf(cfg),
        inputs={"image": input_column},
        output={f: f for f in INFO_FIELDS},
        computed_first=None,  # SQL columns to declare before the binding
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())
```

- Keyword-only parameters with scalar defaults (`str`, `int`, `float`, `bool`);
  they become the CLI options and TUI fields via `params_from_signature`.
- Always go through `cfg.table(name)` so the prefix applies.
- **Order matters on a table:** SQL computed columns first (`computed_first=` or a
  dedicated SQL step), then Function columns. Nothing can be added after a
  Function column.
- **Chaining:** a Function cannot read a computed column. Fuse the work into one
  Function, or `snapshot_table(conn, src, dst, columns=[...])` into a plain table
  and bind there (see `audio/snapshot.py`).
- **Reset:** there is no `drop_columns` on a bound table. `--reset`-style
  behaviour is "drop the table and re-ingest" or a new `--table-name`.
- `out.table_name` may differ from what you asked for if the clone fallback fired;
  read samples from `out.table_name`.

## 5. Register the step (3 edits)

1. In the example's `__init__.py`, build a `Step` with
   `params=params_from_signature(step.run, help=_HELP)` and add it to
   `EXAMPLE.steps`. Set `gpu=True` if it registers a model Function (adds
   `--gpu/--no-gpu`).
2. Add the console script in `pyproject.toml`:
   `my-step = "fe_examples.examples.cli:my_step"` (the attribute is the key with
   `-` → `_`; `cli.py` creates it automatically from the registry).
3. `uv sync` to install the entry point. Add the step to the README runbook.

A **new example** is a new subpackage exporting `EXAMPLE`, imported and appended
to `EXAMPLES` in `fe_examples/examples/__init__.py` (keep `VIDEO` last). Keep
the subpackage import-cheap: no torch/transformers at import time (a test
enforces this).

## 6. One row in, many rows out

A Function that returns a **list** can sit in a view's `FROM` position, where
the server emits one row per element:

```python
from fe_examples.core.views import create_expanded_view

out = create_expanded_view(
    conn=conn,
    cfg=cfg,
    view_name=cfg.table("video_clips"),
    source_table=cfg.table("videos"),
    udf_def=build_video_clips_udf(cfg),  # output_schema=list_of_struct(...)
    arguments=["video"],  # source columns, in parameter order
    alias="clip",
    select=["video_id", "clip.chunk_id", "clip.frame"],
)
```

which issues

```sql
CREATE MATERIALIZED VIEW video_clips AS
SELECT video_id, clip.chunk_id, clip.frame
FROM   videos, fe_examples.video_clips(video) AS clip
```

Rules:

- The output must be a **list** (`list_of_struct(...)`); each element is a row,
  and the alias exposes that element's fields as `alias.field`.
- A Function in `FROM` position **needs an alias**, and `*` must be the only
  column selected if you use it.
- `UNNEST(column)` is the alternative when the list column already exists; it
  takes one top-level list column of the table.
- A `GROUP BY` view reads only its source — it cannot also expand a Function.
- A view has **no replace**: changing one is a drop then a create, so
  `create_expanded_view` leaves an existing view alone.
- The materialized result is an ordinary table, so Function columns bind to it
  normally. `create_expanded_view` falls back to `CREATE VIEW` when the server
  refuses `CREATE MATERIALIZED VIEW`.

See `fe_examples/examples/video/` for the worked example.

## 7. Not used here yet (lancedb 0.41)

Available in the SDK, deliberately not adopted while the cluster behaviour is
unverified. Each would simplify code this repo currently works around:

| Capability | What it replaces here |
|---|---|
| `@udf` on a **class** (`__init__` / `__call__` / `close()`) | the `_MODEL = None` + `global _MODEL` idiom (rule 9) |
| **Initialization fields** (annotated `__init__` params) | `package_udf(globals_override=...)` source rewriting (rule 3) |
| **Batch** params (`pa.Array`, or one `pa.RecordBatch`) | one model forward per row |
| `udf(code=[module, ...])` | helpers copied into every Function body (rule 2) |
| Secrets (`db.create_secret` + `EnvVarSecret`) | `env=` in the catalog, which is plaintext |
| `table.function_errors(...)` | reading `job.failure` after a whole job fails |
| `add_columns(..., auto_refresh_enabled=)` | re-running a step to pick up new rows |

## 8. Config and credentials

`config.yaml` is gitignored and holds the API key. `load_config` also accepts
`LANCEDB_API_KEY` / `LANCEDB_HOST_OVERRIDE` from the environment. Worker-side
environment variables go on the Function via `package_udf(env=...)`; they are
stored in the catalog in plaintext, so `hf_token` is only forwarded when a
builder passes `needs_hf_token=True`.

## 9. Checklists

**New Function**
- [ ] module-level plain `def`, imports/helpers inside, literal constants, `_X = None` cache
- [ ] NULL input handled; never returns `None`; never raises for bad rows
- [ ] `input_schema` + `output_schema` when the hint grammar does not cover the types
- [ ] `build_*_udf(cfg, *, gpu=None, ...)` with `pip=pip_list(...)` or `conda=`
- [ ] tests: body with real data, packaging signature, artifact `exec` (pure Functions)

**New step**
- [ ] `run(cfg, *, ...)` keyword-only scalars; `cfg.table(...)`; SQL before Function
- [ ] `Step` in the example `__init__.py`; console script in `pyproject.toml`; README runbook
- [ ] `make check` green

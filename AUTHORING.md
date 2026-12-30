# Authoring steps, Functions and params

How to add a step, a Function, or a whole example. Read
[`CLI_ARCHITECTURE.md`](CLI_ARCHITECTURE.md) first if the generated CLIs are new
to you.

## 1. Mental model

```
Example  (one modality, e.g. images)
 └── Step  (one CLI + one app form: key, label, title, description, run, params, gpu, requires, tables, views)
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
| Worker defaults and catalog reuse | `fe_examples/core/functions.py` |
| Arrow schema builders | `fe_examples/core/types.py` |
| Refresh flow | `fe_examples/core/refresh.py` |
| 1 → N views (chunking) | `fe_examples/core/views.py` |
| Table writes / snapshots / prefix rules | `fe_examples/core/tables.py` |
| Worker pip pins | `fe_examples/core/package_specs.py` |
| Example registry | `fe_examples/examples/__init__.py` |
| Generated commands | `fe_examples/examples/cli.py` (automatic) + `[project.scripts]` in `pyproject.toml` |
| Shared model Functions | `fe_examples/examples/_shared/` |

## 3. The Function recipe

LanceDB ships Python source. Use `lancedb.function` with SDK 0.43.0b15 or
later. Class Functions that fix constructor arguments need Enterprise
1.18.0-beta.0 with fixed initialization support (see [Install](README.md#install)).

Use `@function` on a module-level function or class when you know the
registration settings at import time. The SDK takes the catalog name from
the Python name unless you pass `name=`. For example, this definition registers
as `text_shape`. A step can pass it directly as `udf_def=text_shape`.

```python
# fe_examples/examples/<example>/<name>.py
from __future__ import annotations

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.types import input_schema, nullable_input, struct_out

MIN_LEN = 3  # module constants: copied into the artifact


@function(
    input_schema=input_schema(nullable_input("text", pa.string())),
    output_schema=struct_out(words=pa.int64(), longest=pa.int64()),
    env=DEFAULT_WORKER_ENV,
    gpu=False,
)
def text_shape(text: str) -> dict:
    """One row in, one struct out. Everything it needs is inside."""
    import re  # imports live in the body

    if text is None or not text.strip():
        return {"words": 0, "longest": 0}  # NULL input → neutral non-null output
    words = [w for w in re.split(r"\W+", text) if len(w) >= MIN_LEN]
    return {"words": len(words), "longest": max((len(w) for w in words), default=0)}
```

Use a `build_*_udf` builder when a step option changes the registered
definition. The app and the site discover both forms in `fe_examples.examples`.
For example, [MiniLM](fe_examples/examples/_shared/minilm.py) needs the
requested width for both the constructor and the Arrow schema. Its builder
also resolves the GPU choice after the CLI or app has read the config.

```python
def build_minilm_udf(cfg, *, gpu=None, dim=0):
    width = int(dim) or DIM
    return function(
        name=cfg.function("minilm_embedding"),
        init={"dim": width},
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=vector("embedding", width),
        pip=minilm_pip(),
        gpu=resolve_gpu(cfg, gpu),
        env=DEFAULT_WORKER_ENV,
    )(minilm_embedding)
```

An explicit GPU choice wins, including `False`. CPU Functions set `gpu=False`
even on a GPU cluster. Set package overrides such as `OPENAI_PACKAGE_SPEC`
before starting the process. Decorators read those pins when Python imports
the module.

The SDK validates the callable and its dependencies. The cases in
`tests/test_functions.py` exercise the following rules.

1. **Module-level `def` or `class`.** No closures, lambdas, `functools.partial`,
   bound methods, decorated wrappers (`functools.lru_cache`), `*args`/`**kwargs`,
   or parameter defaults on the callable (the error points you to class
   initialization fields). A nested class is rejected: it would capture its
   enclosing scope.
2. **Worker dependencies.** Keep imports and small helpers inside the body.
   Workers do not have `fe_examples` installed. To share Python code, put it
   in a top-level module and pass the imported module in `code=[...]`. The
   Decisions classes ship [decisions_worker.py](decisions_worker.py) this way.
   Include the module in the project wheel so installed clients can package it.
3. **Module globals are copied by value.** lancedb 0.43 copies `None`, bool,
   int, str, bytes and finite floats; tuples, lists, dicts, sets and frozensets
   of those; PyArrow types, fields and schemas; and NumPy arrays and scalars of
   bool, integer and float dtypes (up to 1 MiB of source each). A loaded model
   or any other object at module scope is rejected ("unsupported global value of
   type …"): create it in the body or in `__init__`. The copy is taken at build
   time. Keep shared constants unchanged. Use annotated constructor arguments
   for any value that varies between versions or bindings (§3b).
4. **Outputs are non-nullable.** Return a neutral value for NULL/garbage input
   (`0`, `""`, `[]`, zero vector, empty struct). A raise counts against the refresh job’s failed-row limit.
5. **Declare nullable inputs — always.** A bare `text: str` hint is a
   *non-nullable* parameter, while `pa.field("x", pa.int64())` and
   `pa.schema([("x", pa.int64())])` are **nullable** — pyarrow's default. The
   two defaults are opposite, so the hints-only path cannot bind to a column
   built the ordinary way. Every table this repo has created on the cluster
   is nullable for exactly that reason. (`video/ingest.py` declares
   `video_id` non-nullable, but that table has not been created yet, so
   whether `nullable=False` survives `create_table` is still untested.) Earlier
   servers refused the mismatch at bind time:

   ```
   400 Bad Request: Function input 'value' type or nullability does not
   match registered parameter 'value'
   ```

   Server 1.17 accepts the binding but skips every row whose input is NULL,
   so those rows stay NULL instead of getting rule 4's neutral value (probed
   2026-12-17). Use
   `input_schema=input_schema(nullable_input(...))` (lancedb 0.42 accepts it
   without `output_schema`; this repo still passes both), or annotate the
   parameter `Optional[T]`, and return a neutral value for `None`
   (rule 4). `tests/test_types.py` fails the build if any Function declares a
   non-nullable input.
6. **Type hints or explicit schemas.** Hints cover `bool/int/float/str/bytes/date/list[T]`.
   Anything else — a fixed-size vector, a struct, `list<struct>`, `float32`, **and
   any batch signature** — needs `input_schema` **and** `output_schema` together
   (names must match the parameters, in order). Builders: `vector`, `float_list`,
   `struct_out`, `list_of_struct`. `bytes` is Arrow `binary` or `large_binary`.
6b. **A big `bytes` input needs a Blob V2 column.** A `bytes` parameter is
   *materialized* into the row the executor hands the Function, and one row may
   not exceed ~133 MB:

   ```
   resource_exhausted: Function 'fe_examples$video_clips' single input row
   exceeds budget after compaction: row_offset=0, rows=1,
   observed_bytes=619091704, budget_bytes=139586437
   ```

   Declare the column `blob_column(name)` (write it with `blob_values`) and
   annotate the parameter `BlobReader`: the packager tags it
   `blob_access="reader"` and the worker gets a seekable reader that pulls only
   the ranges the body reads. Read **forward** — a reader re-fetches what it has
   already passed. `video/clips.py` is the worked example; a few-MB image or PDF
   stays plain `binary`.
7. **The worker runs the client's Python.** `lancedb.function` defaults
   `python_version` to the interpreter that builds the Function, and
   `requires-python` pins that to 3.12, so a body runs remotely under the
   version the offline tests ran it under. Bump `requires-python` and the
   pins in `package_specs.py` together.
7b. **A Function name holds only alphanumerics and underscores.** The example
   prefix is a catalog *namespace*, not part of the name: `cfg.function(name)`
   is bare and `cfg.namespace_path` carries `["fe_examples"]`, which
   `ensure_function` passes to the catalog. (`lancedb.functions._FUNCTION_NAME`
   still permits `.` and `-`, so a dotted name passes client validation and is
   refused by the server — one for the bug bash.)
8. **pip XOR conda.** `pip=pip_list(...)` uses the pins in `package_specs.py`;
   `conda=["ffmpeg"], conda_channels=["conda-forge"]` for system packages.
9. **A model Function is a class.** The instance keeps the model between
   batches and releases it in `close()`.

### 3b. Class Functions

Column options alone do not require a builder. For example, the decorated
`pdf_chunks` class takes chunk size and overlap when the step binds a column.

Fix an annotated constructor argument with `init=` when it defines the output
schema or the identity of the Function. Leave it out of `init=` when each
column should choose its own value.

This example runs in a Python file with just LanceDB and PyArrow installed.
The output has exactly `width` entries, including for NULL input. Each column
can choose the shortest word it counts.

```python
import pyarrow as pa
from lancedb import function

WIDTH = 3


@function(
    init={"width": WIDTH},
    output_schema=pa.list_(pa.field("item", pa.int64(), nullable=False), WIDTH),
    gpu=False,
)
class word_lengths:
    def __init__(self, width: int, min_length: int = 1):
        self.width = width
        self.min_length = min_length

    def __call__(self, text: str | None) -> list[int]:
        sizes = [len(w) for w in (text or "").split() if len(w) >= self.min_length]
        return (sizes + [0] * self.width)[: self.width]


batch = pa.record_batch({"text": ["a red shirt", None]})
result = word_lengths.dry_run(batch, init={"min_length": 2})
assert result.values.to_pylist() == [[3, 5, 0], [0, 0, 0]]
```

The version stores `width` in `signature.fixed_initialization`. Only
`min_length` appears in `signature.initialization`. A binding can omit it to
use the default or pass a constant, as in
`fn(text=col("description"), min_length=2)`. In a step, pass
`initialization={"min_length": 2}` to `add_function_column`. Supplying
`width` again raises an error, even if the value is unchanged.

You can inspect both sets of arguments before registration. Add these lines
to the same file and run it again.

```python
sig = word_lengths.registration_request.signature
assert {arg.field.name: arg.value for arg in sig.fixed_initialization} == {"width": 3}
assert [field.name for field in sig.initialization] == ["min_length"]

short_words = word_lengths.dry_run(batch, init={"min_length": 1})
assert short_words.values.to_pylist() == [[1, 3, 5], [0, 0, 0]]
```

After registration, inspect `fn.signature` on the returned version or use
`uv run functions describe NAME --version N`. The CLI lists the values under
`fixed init`. The app labels those rows `fixed` in Browse › Functions.

In [MiniLM](fe_examples/examples/_shared/minilm.py), `dim` fixes the width.
The binding chooses a compatible checkpoint and sequence length. The default
`all-MiniLM-L6-v2` produces 384 values. The 512-wide Enterprise check used
`sentence-transformers/distiluse-base-multilingual-cased-v2` on a second
version of the same class. Changing `dim` alone cannot resize a model. In
[CLIP](fe_examples/examples/_shared/clip.py), a version fixes the checkpoint
as well, so a SQL view can call it with just the frame column. Two checkpoints
can share a source digest and output schema. That is why `find_registered`
compares the entire signature.

[PDF chunking](fe_examples/examples/pdf/document.py) takes both window settings
per binding. The step checks the overlap before it declares the columns.
The [debugging demo](fe_examples/examples/debugging/seed_errors.py) passes
`fail_every` directly to the registered version beside `value=col("value")`.

#### Model loading and batching

Each worker instance loads its model on the first batch that needs it and
reuses it for later batches. Instances do not share state.

- **Batch bodies must return an Arrow array** matching `output_schema` exactly,
  with one element per input row — including the neutral value for rows the
  model never saw. Build the output positionally (`rows = [None] * len(input)`),
  not by appending only the rows you processed.
- **Batch only where it is actually free.** `audio/tts.py` keeps a per-row model
  call inside its batch `__call__`: padding a VITS batch produces waveforms that
  need trimming by predicted length, and getting that wrong corrupts audio
  silently. The per-instance load is the win there.
- **Testing a batch body** needs no weights: construct the class, assign the
  stubbed checkpoint to its private attribute, and call it with a `pa.Array`.
  See `test_clip_batch_handles_nulls_and_undecodable_bytes`.

### 3c. Functions that call an external API

The OpenAI probe is a scalar Function. The other OpenAI Functions in
`fe_examples/examples/openai_api/` use classes whose `_load()` builds an API
client. The following rules apply when calling the API from a worker.

- **Credentials are Secrets.** Register with `secrets=[openai_secret(cfg)]`
  (§8); the client finds `OPENAI_API_KEY` itself. Check the Secret exists
  before registering (`common.openai_secrets`), so a missing one says how to
  create it.
- **Decide per failure whether the row is answered.** A refresh only fills
  NULL rows, so a neutral value is permanent:

  | Situation | Body does | Row |
  |---|---|---|
  | NULL or blank input | neutral value, `status="empty"` | filled |
  | The API rejects this row (400, 422) | neutral value, `status="rejected"` | filled |
  | A 400 naming a request parameter, or two or more rows rejected with no success in between (counted across batches) | raise | NULL, computed again |
  | One Decisions question refused | `NaN` for it, its name in `status` | filled |
  | 429, 5xx, timeout after the SDK's retries | raise | NULL, computed again |
  | 401, 403, unknown model, no quota | raise at once, naming `openai-setup` | NULL |

  Never put the API's error text in a column or an exception message: an
  authentication error echoes part of the key. Raise `from None`.
- A Decisions question set determines the output columns. Pass
  `init={"questions_json": questions_json}` and build the Arrow schema with
  `decision_struct(questions_json)` from that same string. The product and
  FineWeb examples each decorate a subclass of `decisions_worker.OpenAIDecisions`
  with `@function(code=[decisions_worker], ...)`. They share the request logic.
  A column can still choose its model and concurrency at binding time.
- **Bound what one refresh can send.** A refresh cannot be capped by row
  count, so each step binds to its own `openai_*` copy of at most `--rows`
  rows (`common.ensure_snapshot`) and logs a cost estimate first.
  Concurrency within an instance is the `max_concurrency` initialization
  field; the platform decides how many instances run.
- **Share a rate limit across instances.** Every executor process runs its
  own instance of the Function, so a limiter inside one sees only its own
  traffic. `openai_api/bulk_embedding.py` handles this in four parts:
  - It splits the account's limit by a planned instance count, passed as an
    initialization field.
  - It pins one executor process per worker with
    `refresh_column_async(max_executor_processes_per_worker=1)`.
  - It learns the real limit from OpenAI's `x-ratelimit-*` headers, which are
    org-wide.
  - It turns the SDK's retries off and retries itself, so every retry shows up
    in a diagnostic column.

  `openai_api/bulk_plan.py` does the client-side sizing.

Test the body with a stub client on `self._client` that returns the SDK's
real response types and raises its real exception classes
(`tests/test_openai_features.py`).

### Struct outputs

`output_schema=struct_out(a=pa.int64(), b=pa.string())` and return a dict.
In the step, `output={"a": "col_a", "b": "col_b"}` expands the struct into
sibling columns (one atomic binding), while `output="stats"` keeps one struct
column.

### Testing a Function offline

```python
def test_body():  # the decorated definition is callable locally
    assert image_info(png_bytes)["width"] == 64
    assert image_info(None) == {"file_size": 0, "width": 0, "height": 0, "mode": ""}


def test_packaging():
    assert image_info.registration_request.signature.output.kind == "named_struct"
    batch = pa.record_batch({"image": [png_bytes, None]})
    result = image_info.dry_run(batch)
    assert result.values.field("width").to_pylist() == [64, 0]
```

## 4. The step recipe

```python
# fe_examples/examples/<example>/<step>.py
from fe_examples.examples.images.imageinfo import INFO_FIELDS, image_info
from fe_examples.examples.images.ingest import IMAGE_COLUMN, TABLE


def run(cfg: Config) -> None:
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(TABLE),
        udf_def=image_info,
        inputs={"image": IMAGE_COLUMN},
        output={f: f for f in INFO_FIELDS},
        computed_first=None,  # SQL columns to declare before the binding
    )
    logger.info("done: %s", out.summary())
```

- Keyword-only parameters with scalar defaults (`str`, `int`, `float`, `bool`)
  become the CLI options and the app's form fields via
  `params_from_signature`. Make one only for what changes the step's result
  (rows, a model, a chunk size, a query) or a path to the user's own files.
- Table and column names are module constants, shared with the steps that read
  them (`TABLE`, `IMAGE_COLUMN` in `images/ingest.py`), not options: each step
  relies on the names the previous one used. List the step's tables in
  `Step(tables=...)`.
- Timeouts come from config (`cfg.register_timeout`, `cfg.refresh_timeout`,
  the defaults of `add_function_column`); polling and write retries keep the
  helpers' defaults.
- Always go through `cfg.table(name)` so the prefix applies.
- **Column order is free:** SQL and Function columns can be added to a table in
  any order, including after a Function column. `computed_first=` declares SQL
  columns before the binding so the Function can read them.
- **Chaining:** a Function can read a computed column, either a SQL expression
  or another Function's output. Bind it with `inputs={param: "that_column"}`
  and refresh the upstream column first. A row whose computed input is still
  NULL is skipped, even with a nullable parameter, so the body never sees
  `None` from it and the output stays NULL until a later refresh. The pdf
  Function is still fused and audio still snapshots (`audio/snapshot.py`)
  because both were written before chaining worked. They don't need to stay
  that way.
- **Reset:** `drop_columns` works on a bound table, except on a column another
  binding reads (refused: "schema evolution of 'c' is not supported: a
  Function binding reads or writes it"). The repo's `--reset` still drops the
  table and re-ingests.
- `out.table_name` may differ from what you asked for if the clone fallback fired
  (only on a server that refuses a second binding; the current one does not).
  Read samples from `out.table_name`.

## 5. Register the step (3 edits)

1. In the example's `__init__.py`, build a `Step` with
   `params=params_from_signature(step.run, help=_HELP)` and `tables=(...)`, and
   add it to `EXAMPLE.steps`. Set `gpu=True` if it registers a model Function (adds
   `--gpu/--no-gpu`). Give it a `label` of a word or two ("Embed"): the app's
   tabs read "3 - Embed", and a blank label falls back to the full `title`. If
   the step creates one of its `tables` as a view, list it in `views` too.
   `requires` names other steps by key ("run ingest-images first"); the app
   shows that as "Run step 1 (Ingest images) first." and turns this step's
   flags in its help text into field labels.
2. Add the console script in `pyproject.toml`:
   `my-step = "fe_examples.examples.cli:my_step"` (the attribute is the key with
   `-` → `_`; `cli.py` creates it automatically from the registry).
3. `uv sync` to install the entry point. Add the step to the README runbook.

A **new example** is a new subpackage exporting `EXAMPLE`, imported and appended
to `EXAMPLES` in `fe_examples/examples/__init__.py` (keep `VIDEO` last). Keep
the subpackage import-cheap: no torch/transformers at import time (a test
enforces this). Give it an entry in `EXAMPLE_NAV` (`fe_examples/app/model.py`):
its section and short name in the Streamlit app's menu, or add its name to
`HIDDEN_EXAMPLES` there to leave it out of the app. A test fails until it has
one or the other.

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

For version 1, the helper generates this SQL.

```sql
CREATE MATERIALIZED VIEW video_clips AS
SELECT video_id, clip.chunk_id, clip.frame
FROM   videos, UNNEST(fe_examples.video_clips@1(video)) AS expanded(clip)
```

Both view helpers pin the version returned by `ensure_function`. Without
`@1`, SQL would use the latest version, which might have different clip
settings. Enterprise 1.18.0-beta.0 rejected a direct
`FROM videos, fe_examples.video_clips@1(video) AS clip` with
`invalid view name 'video_clips@1'`. Keep the call inside `UNNEST` in
`FROM`. A versioned call works directly in `SELECT`.

- The output must be a **list** (`list_of_struct(...)`); each element is a row,
  and the alias exposes that element's fields as `alias.field`.
- A Function in `FROM` position **needs an alias**, and `*` must be the only
  column selected if you use it.
- `UNNEST(column)` is the alternative when the list column already exists; it
  takes one top-level list column of the table.
- A `GROUP BY` view reads only its source — it cannot also expand a Function.
- A view has **no replace**: changing one is a drop then a create, so
  `create_expanded_view` leaves an existing view alone.
- A materialized view takes **no Function columns** (server 1.17). To compute a
  Function feature over one, make another view with the call in its SELECT:
  `create_function_view` (see `video/frame_embed.py`). A SQL call passes no
  initialization values in these views. Fix `clip_seconds` and `max_clips`
  with `function(init=...)` so the call needs only the video column.
  Both helpers fall back to `CREATE VIEW` if the server refuses materialization.
- **Bound what one row produces.** The fan-out multiplies the payload: N
  elements of a `list<struct>` all come back in one Function result, against the
  same per-row budget the input has (rule 6b). The video chunker caps the clip
  count *and* downscales each clip.

See `fe_examples/examples/video/` for the worked example.

## 7. Not used here yet (lancedb 0.43)

Available in the SDK, deliberately not adopted while the cluster behaviour is
unverified. Each would simplify code this repo currently works around:

| Capability | What it replaces here |
|---|---|
| `table.fetch_blobs` / `fetch_blob_files` | reading a Blob V2 column back on the *client* (the video example only streams it worker-side) |
| `table.function_errors(...)` | reading `job.failure()` after a whole job fails |
| `add_columns(..., auto_refresh_enabled=True)` | re-running a step to pick up new rows. Only the bulk embedding step sets it, and only to turn the bind-time refresh *off* |

Already adopted: class Functions, initialization fields and batch `__call__`
(§3b), a Function in a view's `FROM` position (§6), `BlobReader` inputs
over a Blob V2 column (rule 6b), and Secrets (§8).

## 8. Config and credentials

`config.yaml` is gitignored and holds the API key. `load_config` also accepts
`LANCEDB_API_KEY` / `LANCEDB_HOST_OVERRIDE` from the environment. Pass non-sensitive
worker settings as `env=DEFAULT_WORKER_ENV` or merge overrides last, as in
`env={**DEFAULT_WORKER_ENV, "TIKTOKEN_CACHE_DIR": cache_path}`.
Both `env` and fixed constructor values are visible in the catalog.

`DEFAULT_WORKER_ENV` directs the Hugging Face and torch caches to writable
directories under `/run/lance/work`. It also suppresses download progress
and disables tokenizer parallelism. Keep these settings in
[`core/functions.py`](fe_examples/core/functions.py) until the worker
defaults have been verified. A builder can add its own cache path without
changing the shared dictionary.

A credential is a **Secret** (`fe_examples/core/secrets.py`). That includes a
Hugging Face token, should a gated model ever need one: no example does, and
the config has no setting for it. Store it once with `ensure_secret`, then
register the Function with the binding:

```python
add_function_column(..., secrets=[openai_secret(cfg)])  # an EnvVarSecret
```

The value arrives in the bound environment variable on the worker, and the
body reads it as it would any other (`openai.OpenAI()` finds
`OPENAI_API_KEY` itself). No API returns a stored value, so nothing in this
repo can log one. The binding is part of the Function version: the same body
registered without it is a different version, and `find_registered` never
reuses it. Catch the typed errors lancedb 0.42 raises (`SecretNotFoundError`,
`AlreadyExistsError`); on a cluster that runs Secret calls as SQL jobs they
arrive as `JobFailedError` instead, and `core/secrets.py` handles both. `openai-setup` stores the OpenAI key; the OpenAI feature steps bind it (§3c).

## 9. Checklists

**New Function**
- [ ] module-level `def` or class, helpers inside or shipped via `code=`, constants LanceDB can copy (rule 3)
- [ ] NULL input handled; never returns `None`; never raises for bad rows
- [ ] `input_schema` + `output_schema` when the hint grammar does not cover the types
- [ ] Use `@function` for a fixed definition. If step options change the version,
      call `function(...)(target)` in a `build_*_udf` builder. Pass
      `env=DEFAULT_WORKER_ENV` and either `gpu=resolve_gpu(cfg, gpu)` or `gpu=False`.
- [ ] Use `init=` for settings shared by a version and pass column-specific
      arguments when binding. Test the output type and NULL handling for each width.
- [ ] tests: body with real data, packaging signature, artifact `exec` (pure Functions)

**New step**
- [ ] `run(cfg, *, ...)` keyword-only scalars; `cfg.table(...)`; SQL before Function
- [ ] `Step` in the example `__init__.py` with a short `label` for the app's tab; console script in `pyproject.toml`; README runbook
- [ ] `make check` green

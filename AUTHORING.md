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

LanceDB ships a Function as **source text**. `lancedb.function` reads the
function's or class's source, re-emits its imports, copies in the module
globals it references, and rejects what it cannot ship. That gives one shape
every Function in this repo follows:

```python
# fe_examples/examples/<example>/<name>.py
from __future__ import annotations

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.types import input_schema, nullable_input, struct_out

MIN_LEN = 3  # module constants: copied into the artifact


def text_shape(text: str) -> dict:
    """One row in, one struct out. Everything it needs is inside."""
    import re  # imports live in the body

    if text is None or not text.strip():
        return {"words": 0, "longest": 0}  # NULL input → neutral non-null output
    words = [w for w in re.split(r"\W+", text) if len(w) >= MIN_LEN]
    return {"words": len(words), "longest": max((len(w) for w in words), default=0)}


def build_text_shape_udf(cfg):
    return package_udf(
        text_shape,
        cfg=cfg,
        name="text_shape",  # bare; the namespace comes from cfg.namespace_path
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=struct_out(words=pa.int64(), longest=pa.int64()),
        pip=(),
        gpu=False,  # CPU work: never takes the config's GPU marker
    )
```

That is the shape for a **cheap, stateless** Function (`fineweb/text_stats.py`,
`images/imageinfo.py`, `pdf/document.py`, `video/clips.py`). A Function that
loads a **model** is a class instead — see §3b. Only model builders take
`gpu=None` (→ the config's `gpu`, or the step's `--gpu/--no-gpu`). A CPU
Function pins `gpu=False`: with `gpu: true` in the config it would otherwise
hold a GPU for scalar work, and lancedb 0.42.0b20 warns about exactly that
("GPU Function … uses a scalar callable") every time it is built.

Rules. lancedb raises at build time, with a message that names the fix, if you
break rule 1 or 3, and warns about rule 2. `package_udf` adds no checks of its
own; `tests/test_functions.py` asserts lancedb still rejects each rule 1 shape.

1. **Module-level `def` or `class`.** No closures, lambdas, `functools.partial`,
   bound methods, decorated wrappers (`functools.lru_cache`), `*args`/`**kwargs`,
   or parameter defaults on the callable (the error points you to class
   initialization fields). A nested class is rejected: it would capture its
   enclosing scope.
2. **Everything inside the body.** Imports and helper functions live in the body.
   Modules from this package are not installed on the worker: lancedb turns a
   reference to one into an import and warns ("a local module the Function's
   environment may not be able to import"), and the worker then fails on it.
   *(`function(code=[module, ...])`, new in 0.41, ships real modules with the Function.
   Unused here so far; see §7.)*
3. **Module globals are copied by value.** lancedb 0.43 copies `None`, bool,
   int, str, bytes and finite floats; tuples, lists, dicts, sets and frozensets
   of those; PyArrow types, fields and schemas; and NumPy arrays and scalars of
   bool, integer and float dtypes (up to 1 MiB of source each). A loaded model
   or any other object at module scope is rejected ("unsupported global value of
   type …"): create it in the body or in `__init__`. The copy is taken at build
   time, and a worker's changes stay in its own process. `globals_override`
   rebinds a constant before packaging, so the new value is the one copied.
   Reach for it only when the value changes the **output schema** (a vector
   width, a question set), since that is part of the Function's identity;
   anything else that varies per binding is an initialization field (rule 9).
   Some builders still override other values. `pdf/document.py` (chunk sizes)
   and `debugging/faulty.py` (`FAIL_EVERY`) are bound as table columns and
   could take initialization fields instead. `video/clips.py` (clip length) and
   the CLIP checkpoint for `video` frame-embed reach the server as a view's
   SQL, which passes no initialization values (§6).
4. **Outputs are non-nullable.** Return a neutral value for NULL/garbage input
   (`0`, `""`, `[]`, zero vector, empty struct). A raise fails the whole refresh job.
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
9. **A model Function is a class.** `__init__` takes the checkpoint as
   *initialization fields*, `__call__` takes a `pa.Array` and runs the model once
   per batch, `close()` releases it. See §3b.

### 3b. Class Functions: state, initialization fields and batching

Every model Function in this repo (`_shared/clip.py`, `_shared/blip.py`,
`_shared/minilm.py`, `audio/tts.py`, `audio/whisper.py`) follows one shape:

```python
class clip_image_embedding:
    def __init__(self, model_name: str = "", pretrained: str = ""):
        self.model_name = model_name or CLIP_MODEL  # initialization fields
        self._clip = None

    def _load(self):  # lazy, once per instance
        if self._clip is None:
            ...
        return self._clip

    def __call__(self, image: pa.Array) -> pa.Array:  # one call per batch
        ...
        return pa.array(rows, type=pa.list_(pa.field("item", pa.float32(), False), DIM))

    def close(self) -> None:
        self._clip = None
```

- **Initialization fields** are the annotated `__init__` parameters. They are
  constants of a *binding*, not of the Function version, so one registered
  version serves every checkpoint. A parameter with a default is nullable
  (omittable at bind time); one without must be supplied. Pass them from the
  step with `add_function_column(..., initialization={...})` — each model module
  exports a `*_initialization()` helper that builds the dict.
- **The load is lazy**, not done in `__init__`, so constructing the Function
  locally (tests, `describe`) stays cheap. A remote instance still loads at most
  once; an instance serves many batches of one binding, but state is not shared
  across instances or workers.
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

The OpenAI Functions (`fe_examples/examples/openai_api/`) are class Functions
whose `_load()` builds an API client instead of a model. Five rules on top of
§3b:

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
- **The output schema is a module string.** A Decisions question set decides
  the output columns, so it is a JSON string constant (`QUESTIONS_JSON`)
  rebound with `globals_override` per Function, and
  `core.types.decision_struct()` builds the Arrow schema from the same string.
  One class therefore serves several question sets as several Functions.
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
from fe_examples.examples.images.ingest import IMAGE_COLUMN, TABLE


def run(cfg: Config) -> None:
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(TABLE),
        udf_def=build_image_info_udf(cfg),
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
- A materialized view takes **no Function columns** (server 1.17). To compute a
  Function feature over one, make another view with the call in its SELECT:
  `create_function_view` (see `video/frame_embed.py`). A SQL call passes no
  initialization values, so bake settings into the version. Both helpers fall
  back to `CREATE VIEW` when the server refuses `CREATE MATERIALIZED VIEW`.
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
| `function(code=[module, ...])` | helpers copied into every Function body (rule 2) |
| `table.fetch_blobs` / `fetch_blob_files` | reading a Blob V2 column back on the *client* (the video example only streams it worker-side) |
| `table.function_errors(...)` | reading `job.failure()` after a whole job fails |
| `add_columns(..., auto_refresh_enabled=True)` | re-running a step to pick up new rows. Only the bulk embedding step sets it, and only to turn the bind-time refresh *off* |

Already adopted: class Functions, initialization fields and batch `__call__`
(§3b), a Function in a view's `FROM` position (§6), `BlobReader` inputs
over a Blob V2 column (rule 6b), and Secrets (§8).

## 8. Config and credentials

`config.yaml` is gitignored and holds the API key. `load_config` also accepts
`LANCEDB_API_KEY` / `LANCEDB_HOST_OVERRIDE` from the environment. Worker-side
environment variables go on the Function via `package_udf(env=...)`, layered
over `DEFAULT_WORKER_ENV` (the model cache paths). They are stored with the
Function in plaintext and `functions describe` shows them, so lancedb's own
docstring says `env` is not for credentials.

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
- [ ] module-level `def` or class, imports/helpers inside, constants lancedb can copy (rule 3)
- [ ] NULL input handled; never returns `None`; never raises for bad rows
- [ ] `input_schema` + `output_schema` when the hint grammar does not cover the types
- [ ] `build_*_udf(cfg, ...)` with `pip=pip_list(...)` or `conda=`; `gpu=None` for a
      model Function, `gpu=False` pinned for CPU work
- [ ] tests: body with real data, packaging signature, artifact `exec` (pure Functions)

**New step**
- [ ] `run(cfg, *, ...)` keyword-only scalars; `cfg.table(...)`; SQL before Function
- [ ] `Step` in the example `__init__.py` with a short `label` for the app's tab; console script in `pyproject.toml`; README runbook
- [ ] `make check` green

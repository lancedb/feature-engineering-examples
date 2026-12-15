# feature-engineering-examples — LanceDB Feature Engineering V2 examples

End-to-end example pipelines for **Feature Engineering V2** (FEv2, the
registered-Function system in LanceDB Enterprise): ingest text, images, PDFs and
audio into LanceDB tables, then compute feature columns with **SQL computed
columns** and **Python Functions** that run on the cluster.

This is the FEv2 port of [`geneva-examples`](https://github.com/lancedb/geneva-examples).
It keeps that repo's shape — a declarative `Example → Step → Param` spec that
generates one CLI per step plus a Streamlit app — and swaps every Geneva
construct for its FEv2 equivalent. It doubles as a **bug-bash harness**:
every step exercises one part of the platform (registration, SQL columns, struct
expansion, model environments, conda, Secrets, failure inspection), and the
[bug-bash notes](#bug-bash-notes) list what to watch. Remote mode only. An
optional [OpenAI section](#openai-optional) calls the OpenAI API from Functions,
with the key delivered as a LanceDB Secret.

- New to the CLIs? Read [`CLI_ARCHITECTURE.md`](CLI_ARCHITECTURE.md).
- Adding a step or a Function? Read [`AUTHORING.md`](AUTHORING.md).
- Chunking one row into many (video): [`fe_examples/examples/video/README.md`](fe_examples/examples/video/README.md).
- Rather use a browser? `make run` serves the [Streamlit app](#web-app-streamlit).
- Rather read a guide? [`docs/site/`](docs/site/README.md) builds a site about
  Functions and the app (`make -C docs/site serve`), published to GitHub Pages
  from `main`.

## How it works

```mermaid
flowchart LR
  HF[("Hugging Face<br/>oxford-iiit-pet")]
  PDFS[("./data/pdfs")]
  VIDS[("./data/videos")]
  FW[("Hugging Face<br/>fineweb-edu")]

  subgraph driver["Your machine (CLIs / app)"]
    ING["fineweb-sample / ingest-*"]
    SQL["fineweb-sql-features"]
    FN["fineweb-text-stats / image-info / chunk-pdfs<br/>embed / caption / embed-products<br/>synthesize-audio / transcribe-audio<br/>chunk-videos / frame-embed<br/>openai-* (optional)"]
    OPS["jobs / functions / stats / cleanup / app"]
  end

  subgraph cloud["LanceDB Enterprise (FEv2)"]
    TABLES[("fe_examples_* tables")]
    CATALOG[["Function catalog<br/>fe_examples.* versions"]]
    JOBS[["jobs: function_bake<br/>function_refresh / computed_refresh"]]
    SECRETS[["Secrets<br/>fe_examples/openai_api_key"]]
  end

  OAI[("api.openai.com")]

  HF --> ING
  PDFS --> ING
  VIDS --> ING
  FW -- "stream N rows" --> ING
  ING --> TABLES
  SQL -- "add_columns(computed=...)<br/>refresh_column_async" --> JOBS
  FN -- "create_function_async" --> CATALOG
  FN -- "add_columns(fn(col(...)))<br/>refresh_column_async" --> JOBS
  JOBS -- "fill NULL rows" --> TABLES
  SECRETS -. "OPENAI_API_KEY" .-> JOBS
  JOBS -. "openai-* Functions" .-> OAI
  OPS -. "list_jobs / open_job<br/>list_functions / schema" .-> cloud
```

Three primitives, used by every feature step
([`fe_examples/core/refresh.py`](fe_examples/core/refresh.py)):

1. **Register** — `db.create_function_async(udf).wait()` bakes the Function's
   pip/conda environment on the cluster and returns an immutable, content-addressed
   version. Re-registering an unchanged Function returns the existing version.
   The repo registers on every run: the catalog reports a source digest but not
   the environment, so it cannot tell a pin bump from an unchanged Function
   (ENT-3744).
2. **Bind** — `table.add_columns({"words": fn(text=col("text"))})` declares a
   column computed by that exact version, or
   `table.add_columns(computed={"c": "<SQL>"})` declares a SQL expression column.
   Nothing is computed yet; the column is all NULL.
3. **Refresh** — `table.refresh_column_async("words").wait()` runs a server job
   that fills the NULL rows. It is incremental: append rows and refresh again,
   only the new rows are computed.

## Repository layout

```
fe_examples/
├── core/         config, connect, spec → CLI, Function packaging, refresh flow, jobs, tables
│   ├── functions.py   package_udf / ensure_function (worker env, gpu default, constant overrides; catalog reuse)
│   ├── secrets.py     store a credential as a Secret; the OPENAI_API_KEY binding
│   ├── refresh.py     add_computed_columns / add_function_column (replaces Geneva's backfill runner)
│   ├── tables.py      write_table, snapshot_table, prefix rules, computed-column metadata
│   ├── types.py       vector / struct_out / list_of_struct / nullable_input / decision_struct schema builders
│   ├── views.py       create_expanded_view (a Function in FROM position, 1 → N) / create_function_view (a Function in the SELECT)
│   └── jobs.py        Job/JobInfo formatting shared by the CLI, the app and the refresh flow
├── examples/     one subpackage per example; each exports EXAMPLE (spec) + step modules
│   ├── fineweb/  images/  pdf/  text/  audio/  debugging/  video/
│   ├── openai_api/   optional: openai-setup + Moderations, Embeddings, Decisions and bulk-embedding Functions
│   └── _shared/  clip.py  blip.py  minilm.py  (model Functions used by >1 example)
├── ops/          jobs, functions, stats, cleanup, delete-table CLIs
└── app/          Streamlit app (make run): Overview · Text · Media · Browse · Tools
tests/            offline: real lancedb packaging + in-memory fakes for the connection
.streamlit/       the app's theme (lancedb.com, as in the Reverie demos)
```

### Not ported from `geneva-examples`

**UDF Studio** (`geneva_examples/apps/`) — a Gradio sandbox that ran a draft
`transform`/`chunk` function locally on the driver, with starter templates and a
local library for works in progress. Deliberately left out: it never touches a
cluster, and this repo's job is to exercise the Feature Engineering V2 surface
against a real one. Its templates would need rewriting rather than translating
anyway — class Functions with initialization fields, batch `__call__`, and
`list<struct>` for the chunkers. It remains in `geneva-examples` if the local
iterate loop is wanted; the thing that would make it worth porting is catching a
packaging rejection *before* a multi-minute environment bake.

**`reports/`** — one-off reportlab write-ups on the Geneva chunker's memory
behaviour. That chunker does not exist here; chunking is a Function in a view's
`FROM` position, so the analysis would have to be redone rather than ported.

## Install

Requires Python 3.12 (`requires-python`; Functions run on the worker under the same version) and
[`uv`](https://docs.astral.sh/uv/). `lancedb` resolves from the LanceDB Gemfury
index (betas ship there first). The demos cluster needs lancedb 0.43.0b8 or
later: before 0.42 every Function and Secret call gets `404 Route not found`, and
0.42 fails on `get_function` and `describe_secret` ("SQL result is missing string
column ..."), so registering a Function or checking a Secret breaks.

```bash
uv sync --group dev
```

The `--query-text` search demos encode a text query on your machine and need
torch; everything else uses row-to-row vector similarity so the base install has
no ML stack:

```bash
uv sync --group dev --extra search
```

`openai-embed --query-text` embeds its query with OpenAI on your machine instead,
which needs the `openai` extra (`uv sync --group dev --extra openai`). No other
OpenAI step needs anything installed locally. `openai-bulk-report` draws its PDF
with matplotlib, which the `report` extra adds (the dev group already has it).
The [Streamlit app](#web-app-streamlit) needs the `app` extra; the dev group
already has Streamlit, and `make run` adds the extra itself.
`uv sync` removes what the flags you pass leave out, so pass every extra you use
in one command (`uv sync --group dev --all-extras` installs them all).

## Configure

```bash
cp config-example.yaml config.yaml   # gitignored
```

| Key | Default | Meaning |
|---|---|---|
| `lancedb_api_key` | — | API key (or env `LANCEDB_API_KEY`) |
| `host_override` | — | Cluster endpoint (or env `LANCEDB_HOST_OVERRIDE`) |
| `lancedb_region` | `us-west-2` | Region |
| `db_uri` | `db://demos` | Database. `--db-uri` overrides per command |
| `table_prefix` | `fe_examples_` | Prefix for every table the examples create. Functions keep a bare name and live in the `fe_examples` catalog **namespace** (a name may hold only alphanumerics and underscores) |
| `gpu` | `false` | Register model Functions with `@function(gpu=True)`. Model steps also take `--gpu/--no-gpu` |
| `register_timeout_min` / `refresh_timeout_min` | 45 / 240 | How long every step waits for a Function registration (the environment bake) and for a refresh job |
| `on_binding_conflict` | `clone` | If the server refuses a second Function column: `clone` the table to `<table>__<column>` and bind there, or `fail` |

Every command accepts `--config PATH`, `--db-uri`, `--log-level`, and (model
steps) `--gpu/--no-gpu`. The OpenAI key is deliberately not a setting: it is
stored once as a Secret by `openai-setup` (see the [OpenAI runbook](#openai-optional)).

## What changed vs Geneva

| Geneva v1 | Feature Engineering V2 (this repo, lancedb 0.43) |
|---|---|
| `@geneva.udf(data_type=, num_cpus=, num_gpus=, memory=, version=uuid4, manifest=)` | `@function(pip=, conda=, env=, python_version=, gpu: bool, code=)` (`@udf` before 0.42); versions are content-addressed |
| Scalar, batch (`pa.Array`), and stateful class UDFs; cloudpickled | Same three shapes, shipped as **source text** rather than pickles. Every model Function here is now a **class** with a batch `__call__`. No closures, lambdas or nested definitions |
| `setup()` loads the model once | `__init__` takes the checkpoint, and a lazy `_load()` fetches it once per instance; `close()` releases it |
| Factory `build_*_udf(model_id=...)` closes over args | **Initialization fields**: annotated `__init__` parameters are per-binding constants, so `--model-id` no longer forks a Function version. `globals_override` is now only for values that change the *output schema* (a vector width) |
| Helpers in `_shared/` imported by the UDF | `function(code=[module, ...])` ships modules with the Function. (This repo still keeps helpers inside the body) |
| `field_metadata=`, `large_binary`, numpy returns | `binary` or `large_binary`; **no output metadata**; return Python lists. A `bytes` input is materialized into the row (~133 MB budget); a `BlobReader` parameter streams a Blob V2 field instead — the video chunker takes one |
| `input_columns=[...]` | `fn(param=col("column"))`, keyword-only, bare `col()` only |
| `table.add_columns({c: udf}); table.backfill(c, concurrency=, task_size=, ...)` | `add_columns(...)` then `refresh_column_async(c).wait()`, or `auto_refresh_enabled=`/`auto_refresh_interval_seconds=`; resources are the platform's |
| `on_error=skip_on_error()`, `table.get_errors()` | The policy is server-side; read what it skipped with `table.function_errors(job_id=, column=, limit=)` |
| Drop a column and re-backfill to change the UDF | Historically the schema froze once a Function column existed. The error string behind the clone fallback is gone since 0.41 — **unverified on the cluster**, so the fallback stays for now |
| UDF over another UDF's column | Still blocked as far as this repo has tested (computed-on-computed): the pdf Functions stay fused, audio still snapshots |
| `@geneva.chunker` UDTFs, `create_udtf_view`, MV-hosted UDFs | A **Function in a view's `FROM` position** yields one row per element it returns, and `UNNEST(col)` expands a list column. A materialized view refuses Function columns (server 1.17): call the Function in the view's `SELECT` instead. See the [video example](fe_examples/examples/video/README.md) |
| `--mode local` (local Lance + Ray) | Remote only |
| — | **New:** Secrets (`db.create_secret` + `EnvVarSecret`; the OpenAI steps use them), Function namespaces, `db.pause_job`/`resume_job` |

The gap analysis lives outside the repo, shared with the FE team:
`V2_FEATURE_GAPS.md` (written against 0.39.0b8) and the two 0.41 one-pagers
beside it, `FEV2_041_FINDINGS.pdf` and `FEV2_041_VIDEO_UNLOCK.pdf`.

## Web app (Streamlit)

```bash
make run          # or: uv run app — then open http://localhost:8501
```

**LanceDB Functions**: every example's steps as forms, plus viewers for the
tables, jobs and Functions they make. It is themed like lancedb.com (the theme
the Reverie demos use) in a dark and a light mode. It follows the system; the
⋮ menu switches between System, Light and Dark.
Run it from the repository root: Streamlit reads the theme from
`.streamlit/config.toml` in the current directory. Arguments go to
`streamlit run`: `uv run app --server.port 8502`, or
`make run ARGS="--server.port 8502"`.

- **Overview**: the Function namespace and default worker, and a card per
  example with its numbered steps and which of its own tables exist (the
  OpenAI card also names the examples whose tables it reads).
- **Text · Media**: a page per example (FineWeb-Edu, Product search, OpenAI;
  Images, PDFs, Audio, Video; the Debugging demos stay CLI only). Each shows
  the status of its tables (rows, and how much of each computed column is
  filled; views are marked), a numbered tab per step ("1 - Ingest images")
  with its `uv run` command and a form generated from the same `Param` spec as
  the CLI, and the example's tables. **Run** launches the step's console
  script with the sidebar's settings, shows the exact `uv run …` line, and
  streams its output.
- **Browse**: **Tables** (a SQL `where` filter, schema with `ƒ` on computed
  columns, image thumbnails in the grid, row detail with images, audio and the
  5 nearest neighbours by a vector column, an image gallery), **Stats** (every
  example table's rows, version and how full its computed columns are; select
  one for fill progress per column, its schema, vector norms and sample rows;
  the `uv run stats` report is in an expander), **Jobs** (the newest 100 to 1,000 jobs,
  filtered by status and table, example tables only by default; follow, cancel),
  **Functions** (catalog versions; for each, a metadata table, its signature,
  and the source this repo ships for it, highlighted and marked as matching the
  version's source digest or not, since the catalog keeps only the digest; drop)
  and **Runs** (every command the app has started, with its full output to
  download).
- **Tools**: **Cleanup** (dry run first, then confirm) and **Delete table**
  (pick or type the name; refuses `fineweb_edu` and anything without the
  prefix).

The sidebar holds the target: the config path, a `db_uri` override and the log
level; **Reconnect** drops the cached reads. Runs belong to the server process,
so they keep going when you change page. **Stop** ends the local command, not a
job it already started on the cluster: cancel that under Jobs.

## Runbooks

Each step is a console script; `--help` lists its parameters. Table names below
assume the default prefix.

### fineweb-edu text features (start here)

The cheapest full pass through the system. The sample streams from Hugging Face
(`HuggingFaceFW/fineweb-edu`, subset `sample-10BT`), so it needs no preloaded
table on the cluster.

```bash
uv run fineweb-sample --rows 200            # FineWeb-Edu (Hugging Face) → fe_examples_fineweb_sample
uv run fineweb-sql-features                 # char_count, tokens_per_kchar, is_long as SQL computed columns
uv run fineweb-text-stats                   # pure-Python struct Function → word_count, sentence_count, avg_word_len, type_token_ratio
uv run fineweb-embed                        # MiniLM 384-d embedding (torch bake on first registration) + nearest-neighbour demo
```

`fineweb-text-stats` declares the SQL columns itself if they are missing, since
nothing can be added after a Function column. `fineweb-embed` is the second
Function on the table: if the server refuses, the step clones the base columns
into `fe_examples_fineweb_sample__embedding` and binds there.

### Images

```bash
uv run ingest-images                         # 75 oxford-iiit-pet PNGs → fe_examples_images (image, label, image_id, label_cat_dog)
uv run image-info                            # struct Function → file_size, width, height, mode (pillow only)
uv run embed --gpu                           # OpenCLIP ViT-B-32 → embedding (512-d) + similarity demo
uv run caption                               # BLIP → caption
```

This table gets up to three Function columns; it is the main probe of the
second-binding behaviour.

### PDFs

```bash
uv run ingest-pdfs --pdf-dir ./data/pdfs     # doc_id + pdf_bytes (binary); synthetic PDFs if the directory is empty
uv run chunk-pdfs                            # one fused Function → page_count, pages: list<struct>, chunks: list<struct>
```

### Products text

```bash
uv run ingest-products --rows 200            # synthetic catalog (product_id, title, description, category, word_count)
uv run embed-products                        # MiniLM embedding as a Function column + semantic search demo
```

### Audio round trip

```bash
uv run ingest-audio                          # 5 prompts (id, text)
uv run synthesize-audio                      # MMS-TTS → audio: list<float32> @ 16 kHz
uv run transcribe-audio --model-id openai/whisper-tiny   # snapshots audio → fe_examples_audio_wav first, then Whisper → transcript
uv run export-audio --out-dir ./audio_out    # .wav files written client-side
```

The snapshot step exists because a Function cannot read another Function's
output column.

### Video clips (1 → N chunking)

```bash
uv run ingest-videos --video-dir ./data/videos   # video_id + video (a Blob V2 column), one fragment per file
uv run chunk-videos                              # Function in the view's FROM position → one row per clip
uv run frame-embed                               # a video_frames view whose SELECT calls the shared OpenCLIP Function
```

All three steps ran on the demos cluster on 2026-12-10: 2 videos became 33
clips, and `video_frames` got 33 unit-length embeddings on a GPU worker. The
[video README](fe_examples/examples/video/README.md) covers the design, the
cluster runs and what is still open.

### Debugging

Not in the Streamlit app; run these from the CLI.

```bash
uv run demo-errors                           # Function raises on value % 7 == 0 → job FAILS by design; prints failure, events, open_job round trip
uv run demo-errors --fail-every 0            # the success path
uv run demo-ffmpeg                           # conda=["ffmpeg"] environment: proves the conda backend
```

### OpenAI (optional)

Needs an OpenAI account; nothing else in this repository does. The key is read
from your shell once and stored as the LanceDB Secret
`fe_examples/openai_api_key`, and workers receive it as `OPENAI_API_KEY`
through the Secret binding. It never goes into `config.yaml` or the catalog,
and no API returns it.

```bash
OPENAI_API_KEY=sk-... uv run openai-setup   # store (or rotate) the Secret, then run the free models.list() probe on a worker
uv run openai-setup                         # re-run the probe with the stored Secret
uv run functions describe openai_probe      # shows the binding (OPENAI_API_KEY <- openai_api_key), never the key
```

The probe re-creates a one-row `openai_probe` table: `reachable` means the
worker got an HTTP answer from api.openai.com, and `status` says the rest.
`openai-setup` exits non-zero when the probe fails; the Secret is stored either
way, so fix the cause and run it again.

| `status` | Meaning |
|---|---|
| `ok: key delivered; N models listed` | Ready |
| `key delivered; …; not listed: <model>` | Passes with a warning: the key cannot use that model, and the warning names the steps that need it (`gpt-6-luna`: `openai-classify`, `openai-rate`) |
| `no OPENAI_API_KEY (Secret not delivered); …` | OpenAI answered, but the Secret did not reach the worker |
| `…; HTTP 401 (invalid_api_key)` | The stored key is wrong or revoked: rotate it with `OPENAI_API_KEY=sk-... uv run openai-setup` |
| `…; api.openai.com unreachable (…)` | No outbound route from the Function sandbox to OpenAI |

Then the feature steps: `openai-moderate` and `openai-rate` after
`fineweb-sample`, `openai-embed` and `openai-classify` after `ingest-products`.
Each copies at most `--rows` rows (default 200) of that table into its own
`openai_*` table on the first run and binds there,
so a refresh can never send more than that copy. A later `--rows` applies only
when the copy is made; `--reset` copies again, replacing the copy's OpenAI
columns. **Rows sent to these Functions leave the cluster**, and results are not
deterministic: each binding records its model ID, and paid steps log an
estimate before they send anything.

A new Function version cannot be bound onto a copy's existing columns, and a
binding's settings (`--model`, `--max-concurrency`) are fixed when its column is
declared. After a source change, a pin bump (such as the openai SDK pin) or a
changed setting, a re-run stops with `StaleFunctionBinding` and asks you to
re-run with `--reset`. Two steps share each copy (`openai-moderate` and
`openai-rate` on `openai_fineweb`, `openai-embed` and `openai-classify` on
`openai_products`), so a reset clears the other step's columns too.

```bash
uv run openai-moderate      # fineweb_sample -> openai_fineweb: mod_flagged, top category, 13 scores (free)
uv run openai-rate          # Decisions: edu_score (0-5) vs FineWeb-Edu's own score, p_code, p_advert
uv run openai-embed         # products -> openai_products.openai_embedding + similarity demo
uv run openai-classify      # Decisions: predicted_category, price_tier, p_outdoor; accuracy + calibration
```

| Step | Endpoint, default model | Rows | Estimate |
|---|---|---|---|
| `openai-moderate` | Moderations, `omni-moderation-latest` | 200 | free |
| `openai-embed` | Embeddings, `text-embedding-3-small` | 200 | under $0.001 |
| `openai-classify` | Decisions, `gpt-6-luna` | 200 | about $0.01 |
| `openai-rate` | Decisions, `gpt-6-luna` | 200 | about $0.03 |
| `openai-bulk-embed` | Embeddings, `text-embedding-3-small` | 10,000 (up to 100,000) | about $0.14 |

First full run on the demos cluster, 2026-11-10 (lancedb 0.42.0b9, openai
3.46.0), all 200 rows `status=ok` in every step:

| Step | Result |
|---|---|
| `openai-setup` | `ok: key delivered; 98 models listed` |
| `openai-moderate` | 6 of 200 flagged (3.0%): violence 4, self-harm 2 |
| `openai-rate` | Spearman 0.345 against FineWeb-Edu's `score`; mean `edu_score` 2.15 against the dataset's 3.08. The sample's scores only span 2.5–4.6, which keeps the correlation low |
| `openai-embed` | a merino wool jacket's nearest neighbours are all apparel |
| `openai-classify` | category accuracy 100%, 193 rows at confidence ≥ 0.9 (the synthetic catalog's categories are easy to tell apart) |

Prices were read on 2026-10-29 and count input tokens only (Decisions and
Embeddings bill no output). `--model` changes the model per binding;
`openai-embed --dim` changes the width, which is a new Function version.
`openai-embed --query-text "..."` embeds the query on this machine and needs
`uv sync --extra openai` and `OPENAI_API_KEY` in the shell.

What each row gets when OpenAI does not answer (AUTHORING §3c):

| Situation | Row | Next refresh |
|---|---|---|
| NULL or blank input | neutral values, `status` `empty` | skipped |
| OpenAI rejects the row (400) | neutral values, `status` `rejected` | skipped |
| A 400 about the request (model, `dimensions`, a question), or two or more rows rejected with no success in between, across batches | the job fails; rows stay NULL | computed again |
| One Decisions question refused | `NaN` for it, `status` `refused:<names>` | skipped |
| 429, 5xx or timeout after the SDK's retries | the job fails; rows stay NULL | computed again |
| 401, 403, unknown model, no quota | the job fails at once, naming `openai-setup` | computed again |

Neutral values are permanent: a refresh only fills NULL rows. Filter on
`status = 'ok'` (`mod_status` for moderation) before using a column.

#### Bulk embeddings (10k–100k rows)

Embeds a whole table in one refresh at the speed the account's rate limit
allows, and records enough about the run to report on it afterwards. It calls
the synchronous Embeddings endpoint (`POST /v1/embeddings`) from the
Function, not the Batch API, so every request is timed inside the job.

```bash
uv run openai-bulk-ingest            # once: 10,000 FineWeb-Edu docs -> openai_bulk_text (--rows up to 100,000)
uv run openai-bulk-embed             # each run: fresh openai_bulk_embed, embedding + token_count + diagnostics -> reports/openai_bulk/<table>_<UTC>.json
uv run openai-bulk-report            # the newest run file -> a one-page PDF beside it (offline)
```

The ingest step streams the documents (200–2,000 tokens each by FineWeb's count)
into `openai_bulk_text`, a plain table that is never bound, and records its own
timing next to the run files. Ingest once, or again to change `--rows`.

**Every embed run starts from a fresh table.** It replaces `openai_bulk_embed`
with a copy of `openai_bulk_text`'s plain columns, so each run binds an empty
column and times a full refresh. Nothing is incremental, and a Function change
never meets an old binding. The copy also caps what a refresh can send.

**Automatic refresh is off.** By default, declaring a Function column makes the
server start its own refresh with default sizing, racing the one the step
submits. The step binds with `auto_refresh_enabled=False`, so its sized refresh
is the only one. If an automatic job still appears on the table, the run file
lists it under `refresh.automatic_jobs` and the step logs a warning. The run
file always reports the job that did the work.

`openai_bulk_embedding` tokenizes each row once on the worker with tiktoken
(`cl100k_base`) and sends the token IDs, packing each request up to 2,048
inputs and 300,000 tokens. Each row gets these columns:

| Column | Meaning |
|---|---|
| `embedding` | 1536-d vector (`--dim` for less); zeros unless `embed_status` is `ok` or `truncated` |
| `token_count` | the derived column: the row's full cl100k count (`truncated` rows sent their first 8,191) |
| `embed_status` | `ok`, `truncated`, `empty` or `rejected` |
| `batch_id`, `batch_started_ms`, `batch_ms` | the Function call that embedded the row (`host/pid/seq`), when it started and how long it took |
| `batch_rows`, `batch_tokens`, `batch_requests` | its rows, the tokens it sent, and in how many requests |
| `batch_api_ms`, `batch_wait_ms`, `batch_retries` | time in requests (summed over threads), time held by the rate limiter, retried requests |
| `rl_limit_tpm`, `rl_min_remaining_tokens` | the account limit and the lowest org-wide remaining tokens OpenAI reported to that call |

**Sizing to the cluster.** Before binding, the step reads the most recent
refresh jobs and plans for the most workers any of them launched (`--instances`
overrides; 5 on demos before the first bulk run, 25 by the last). It asks for
one executor process per worker. The server's default is 4, and each process is
a separate instance of the Function with its own limiter. It sets the maximum
rows per Function call (`batch_size`) to give every instance at least two
calls, between 256 and 2,048 rows. The executor ramps up to that maximum (see
the fourth run below).

**Rate limits.** Until OpenAI answers, each instance holds to a fixed share:
`85% / instances` of the account's tokens and requests per minute (1M TPM and
3,000 RPM are assumed unless `--tpm` / `--rpm` say otherwise). OpenAI's
`x-ratelimit-*` headers report the org's remaining tokens and requests. Once
one arrives, the instance models OpenAI's bucket: the reported remainder, less
what it has sent since, refilled at the limit per minute. A request goes out
when it takes at most `1 / instances` of the headroom above a 15% reserve. A
lone instance can therefore use the whole limit, while many busy instances
cannot all claim the same headroom. A 429 or 5xx is retried up to 8 times,
honouring `retry-after`. `--tpm` below the account's limit keeps the fixed share
throughout, so the job uses less than the account allows.

| Rows | Tokens (about) | Cost | Time at 1M TPM | at 5M TPM | at 10M TPM |
|---|---|---|---|---|---|
| 10,000 | 7M | $0.14 | ~7 min | ~1.5 min | ~1 min |
| 100,000 | 70M | $1.41 | ~70 min | ~14 min | 7.3 min (measured) |

Times are what the token limit allows, plus about 15 s of scheduling and
commit. Tokens are cl100k counts (about 700 per document).

The run file holds:
- the plan and the cluster profile behind it;
- the job's scheduling timeline from creation to finish (queue, planning, worker launch and cold start, dispatch, execution, publish);
- a progress snapshot per poll;
- every split, with its worker, timing and slot wait, plus CPU and memory use;
- every batch;
- the rate-limit state the instances saw;
- the table's schema, token distribution, status counts, sampled vector norms, sample rows and row 0's nearest neighbours.

The report draws headline numbers, the scheduling phases, every call per
instance, tokens per minute against the limit, the token histogram and batch
statistics on one page.

First run on the demos cluster, 2026-11-10 (500 rows, lancedb 0.42.0b9, openai
3.46.0, tiktoken 0.14.0): all 500 rows `ok`, every column filled, vector norms
0.999–1.001. 349,022 tokens were sent (FineWeb's own count: 357,860), for
about $0.007, with 0 retries.

| Measure | Result |
|---|---|
| Register | 101 s (first bake of the openai + tiktoken environment) |
| Job | 37.8 s |
| Scheduling (creation → first split) | 7.5 s: admission 1.9, queue 0.4, supervisor 2.2, planning 0.6, worker launch 0.6, cold start 1.0, dispatch 0.8 |
| First split → first Function call | 9.2 s, visible only from `batch_started_ms` |
| Execution | 22.1 s |
| Publish + finalize | 8.2 s |
| Workers | 9 launched, 7 ran Function calls; 1 executor process each (as asked) |
| Splits and calls | 25 splits of 20 rows, 64 calls of 2–12 rows (median 8) with `batch_size` 256. Each call was one request of about 5.7k tokens |
| Call time | median 0.31 s; an instance's first call takes 1.7 s (tiktoken loads its encoding) |
| Rate limit | the key's limit is 10M TPM; the run peaked at 1.6M TPM and never dropped below 9.97M remaining |

At this size the server's call granularity limits throughput, not OpenAI.

Second run, 10,000 rows, the same day: all 10,000 rows `ok`, 6,855,140 tokens
(about $0.137), 0 retries, a 10M TPM limit never below 6.76M remaining.

The run also found the automatic-refresh race. The bind started a server
refresh 0.5 s before the step's own, and that automatic job did all the work
with default sizing. The step's job (with `batch_size` 556 and one process per
worker) queued for 58 s, then found nothing left. The run file had captured
the empty job. Both are fixed: automatic refresh is now off, and the run file
reports the job that did the work.

The automatic job, by the server's defaults:

| Measure | Result |
|---|---|
| Workers | 16 launched, 15 ready, 4 executor processes each |
| Scheduling (creation → first split) | 7.1 s: admission 1.1, queue 0.4, supervisor 2.1, planning 0.9, worker launch 0.7, cold start 0.7, dispatch 1.2 |
| Execution | 32.8 s |
| Publish + finalize | 8.6 s |
| Splits and calls | 100 splits of 100 rows, 3–7 calls each: 430 calls, about 23 rows per call |

Splits grow with the table: 10 rows at 200, 20 at 500, 100 at 10k. Calls stay
a few per split.

The Function's per-batch ids collided in that run: every executor process is
pid 1 in its sandbox, so 4 processes per worker shared ids. They now carry a
random suffix.

Third run, 10,000 rows on a fresh copy with automatic refresh off: all 10,000
rows `ok`, $0.137, 0 retries. No automatic job ran, and the step's own refresh
did the work with the plan's sizing:

| Measure | Server defaults (second run) | The plan's sizing (third run) |
|---|---|---|
| `batch_size` · processes per worker | default · 4 | 313 · 1 (honoured) |
| Workers | 16 | 25 (the plan assumed 16) |
| Splits | 100 of 100 rows | 30 of 333 rows |
| Function calls | 430, about 23 rows each | 264, median 32 rows (max 128), 1 request each |
| Scheduling (creation → first split) | 7.1 s | 8.3 s |
| Execution | 32.8 s | 95.9 s |
| Job | 88.9 s | 112.2 s |

A bigger `batch_size` made the splits bigger, and calls a little bigger. The
server still made about 10 calls per split.

**The rate limiter made this run slower.** Calls spent 478 s in total waiting
on it, 75% of call time. Each instance holds to `85% / 16` of the account's
10M TPM, so a 333-row split (about 228k tokens) needs at least 26 s, and
splits took a median 22.9 s. Meanwhile OpenAI never reported less than 9.45M
tokens remaining. The fixed share is too strict whenever fewer instances are
busy than planned: workers start in waves, and in the last 45 s one instance
ran alone at 1/16 of the limit. The limiter now follows OpenAI's headroom
instead (see Rate limits above).

Fourth run, 100,000 rows, with that limiter and `--tpm 10000000`: all 100,000
rows `ok`, 70,337,921 tokens (about $1.41), 0 retries, every column filled.

| Measure | Result |
|---|---|
| Plan | 25 instances, `batch_size` 2,000, 1 process per worker (honoured) |
| Workers · splits | 25, 40 splits of 2,500 rows |
| Scheduling (creation → first split) | 7.0 s |
| Execution | 419.6 s. 70.3M tokens at exactly 10M TPM would take 422 s |
| Publish + finalize | 12.9 s |
| Job | 439.5 s (plan predicted 520 s at 85% of the limit) |
| Throughput | 10.26M TPM averaged over the calls (above 10M because OpenAI's bucket starts full); the lowest remaining OpenAI reported was 1.45M, at the 15% reserve |
| Calls | 677 calls, 787 requests, median 32 rows (max 2,000) |
| Around the job | copying the source 94 s, registering 112 s, reading back 24 s |

The run was bound by the account's token limit, not the cluster: calls spent
most of their time waiting for OpenAI's bucket to refill.

Rows per call follow a ramp inside each chunk of a split: 8, 32, 88, 128, then
the rest of the chunk (670–1,583 rows here, capped at `batch_size`). The next
chunk starts the ramp again. That is why small tables never reach
`batch_size`: 20-row splits stop at 8 rows per call, and 333-row splits at a
median of 32.

## Inspecting state

```bash
uv run jobs                                  # running jobs (add --all, --status failed, --table, --type)
uv run jobs describe <job_id>                # spec, result, failure, events
uv run jobs tail <job_id>                    # follow events until terminal
uv run functions                             # catalog: name, version, namespace, state, image digest, created
uv run functions describe image_info --version 1   # --namespace for another namespace
uv run stats                                 # rows, versions, schema with ƒ markers, filled/NULL per computed column
uv run cleanup --dry-run                     # what would be dropped (prefixed tables only; add --functions)
uv run delete-table fe_examples_images
```

`cleanup` and `delete-table` refuse anything without the prefix and always
refuse `fineweb_edu`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `@function cannot package functions that capture closure values` | The Function is defined inside another function. Make it module-level |
| `Function source references an unsupported global value of type …` | A module global lancedb cannot copy (a model, a client, your own object). Create it in the body or in a class's `__init__` |
| `Function source references module ... that does not import` | The body calls a helper from this package. Inline it |
| `... not supported on a table with registered Function bindings` | You tried to add/drop/alter a column after a Function column. Declare SQL first, or drop the table and re-ingest (`--reset` for the OpenAI steps) |
| `Function input 'x' is computed; computed-on-computed ...` | Function input is a SQL/Function column. Snapshot into a plain table first |
| `create_function` job times out | The first bake of a torch environment can be slow. Raise `register_timeout_min` in `config.yaml` (default 45); the bake is cached by package set |
| `JobFailedError` on refresh | A row raised. `uv run jobs describe <id>` shows `failure` and the events; fix the body's NULL/garbage handling |
| `refresh_column is not supported` | Sync refresh is local-only; the repo always uses `refresh_column_async` |
| Version mismatch on the worker | A Function runs on the worker under the Python that built it (lancedb's default). Build from this project's environment (`uv run`), which `requires-python` pins to 3.12 |
| `MissingSecretError: Secret fe_examples/openai_api_key does not exist` | Store it: `OPENAI_API_KEY=sk-... uv run openai-setup` |
| `OpenAI refused the request: HTTP 401` (or 403, 404, `insufficient_quota`) | The stored key is wrong, lacks the model, or has no quota. Fix the account, then `OPENAI_API_KEY=sk-... uv run openai-setup` |
| OpenAI step fails with `RateLimitError` | 429 after the SDK's retries; the rows stay NULL. Re-run later (the refresh fills only the NULL rows), or lower `--max-concurrency` with `--reset` |
| `OpenAI rejected N rows in a row with no success in between` | A request-level problem (the model, `--dim`, a question set), not bad rows; the job fails and the batch's rows stay NULL. Fix the parameter and re-run with `--reset` |
| `StaleFunctionBinding: … is bound to openai_…@1, but this step built …@2` | The Function changed (source or pin). Re-run the OpenAI step with `--reset` |
| `StaleFunctionBinding: … is bound with …, but this run asked for …` | A binding's settings (a model, a checkpoint) are fixed when its column is declared. Re-run with the bound settings, or start over as the message says (`--reset` for the OpenAI steps) |
| `ProbeFailedError: the OpenAI probe did not pass` | See the `status` table in the [OpenAI runbook](#openai-optional). The Secret is stored; fix the cause and re-run `openai-setup` |
| `404 Route not found` on a Function or Secret call | The client is older than the cluster's API. `uv sync` to the pinned lancedb (0.43.0b8 or later) |

## Bug-bash notes

Things this repo is designed to surface. File them to the Linear project
**Functions: M3 Bug Bash** (team Enterprise) with the step name and repro steps;
the cluster has no `/version` route, so cite the Rust source path from the
error payload instead of a release:

- **Function-name validation disagreed between client and server** — through
  0.41 the SDK's `_FUNCTION_NAME` admitted `.` and `-`, which the server
  refuses. Fixed in 0.42 (lancedb#4724). (Hence the move to namespaces.)
- **`create_namespace(mode="exist_ok")`** — answered `409 Conflict` for an
  existing namespace whatever the mode; on 2026-10-29 it succeeds.
  `core/common.py::ensure_namespace` still treats a conflict as success, for
  servers that predate the fix.
- **Secret errors** — 0.42 adds typed errors (`SecretNotFoundError`,
  `AlreadyExistsError`, …). With 0.42.0b2 the demos cluster still answered
  Secret calls as SQL jobs that fail as `JobFailedError`, cause only in the
  message; with 0.42.0b9 (2026-11-09) a missing Secret is a typed
  `SecretNotFoundError`. `core/secrets.py` handles both. A missing
  *namespace* still reads as a missing Secret (ENT-3370).
- **Client and cluster must match** — after the 2026-11 redeploy, every
  Function and Secret call from 0.41.0b17 got `404 Route not found`. A bare
  404 like that is re-raised, not read as "no Secret".
- **Secret delivery and egress** — `openai-setup` probes both from a worker
  and reports them separately (see the [OpenAI runbook](#openai-optional)).
  First run, 2026-10-29: the Secret was created and `openai_probe@1`
  registered with the binding, then the refresh failed before any row ran:
  *"Function worker provisioner advertises unsupported worker protocol
  version 12"* (`function_refresh_failed`, not retryable). `demo-errors
  --fail-every 0` fails the same way (no Secret, GPU marker), so every
  Function refresh on the cluster was down, not only Secret-bound ones
  (ENT-3369). After the fix and the lancedb 0.42 bump, 2026-11-04: **both
  work** — `ok: key delivered; 140 models listed` in 36 s, every model the
  steps use included.
- **`source_digest` does not cover the environment** — 0.42 returns the
  packaged-source digest but nothing about the runtime (pip/conda packages,
  env, GPU), so a pin bump leaves the digest unchanged. Reusing on the digest
  would keep running the old environment, so `find_registered` reuses only a
  version that reports a comparable runtime, which no 0.41+ catalog does:
  every run registers, and the server hands back the existing version.
  Confirmed 2026-11-10: the openai 3.46 pin registered `openai_probe@2` with
  an unchanged source digest, and re-registering an unchanged Function
  returned the existing version (`openai_moderation@2`, 0 rows recomputed).
- **A batch Function returning a struct** — the Decisions and Moderations
  Functions return a `pa.StructArray` from a batch `__call__`. Works on the
  cluster (2026-11-10): every sibling column filled, 0 NULLs.
- **`NaN` and neutral values survive the write** — a refused Decisions answer
  is `NaN` so it is never recomputed. Check that the column reads back `NaN`,
  not NULL, and that the next refresh skips the row. Not yet exercised: the
  first run (400 Decisions rows) had no refused answers.
- **Partial results of a failed job** — a 429 that outlasts the SDK's retries
  fails the job. Are rows from batches that succeeded before it kept?
- **Does a Secret binding change the Function version?** — the SDK folds the
  bindings into the registration request (`bind_secrets`), so the same body
  registered with and without a Secret should be two versions. Check on the
  cluster with `uv run functions` after `openai-setup`; `find_registered`
  never reuses a version whose bindings differ either way.
- **A lazy `Listing` moves where errors surface** — `list_functions()` returned
  a plain list in 0.39 and returns a lazy `Listing` in 0.41, so the HTTP request
  now happens during iteration. A `try` around the call alone silently stopped
  catching anything (it bit `find_registered`).
- **Second Function column on one table** — the server appends bindings
  (`phalanx/src/rest/table/function_columns.rs`, `bindings.push`), so
  `image-info` → `embed` → `caption` should all land on `fe_examples_images`.
  If the clone fallback fires, that is a bug to file. Confirmed for the OpenAI
  copies on 2026-11-10: moderation + Decisions on `openai_fineweb`, embeddings
  + Decisions on `openai_products_p1`, both appended without a clone.
- **The bulk embedding run** (`openai-bulk-embed`, first run 2026-11-10 at
  500 rows):
  - A struct output with a fixed-size-list field **works**: all 14 sibling
    columns filled, 0 NULLs.
  - **`refresh_column_async(batch_size=...)` caps only the last call of each
    ramp.** Inside a chunk of a split the executor calls with 8, 32, 88 and
    128 rows, then the rest up to `batch_size`, and starts again for the next
    chunk. At 500 rows (20-row splits) calls never passed 12 rows; at 10k
    (333-row splits) the median was 32; at 100k (2,500-row splits) calls
    reached 670–2,000 rows after each ramp. No setting skips the ramp, so
    small tables send many small requests. That costs requests, not tokens.
  - `max_executor_processes_per_worker=1` **is honoured** (`executor_processes`
    1 in every claim).
  - Workers **can reach** tiktoken's download host.
  - 429s: none, but not exercised: the key allows 10M TPM and the run peaked
    at 1.6M.
  - About 9 s pass between the first split starting and the first Function
    call. That is instance start-up, and the job summary does not show it.
- **Binding races an automatic refresh.** `add_columns` defaults to
  `auto_refresh_enabled=True`, so the server starts its own refresh of a new
  Function column at bind time, with default sizing. It ran 0.5 s before the
  step's own `refresh_column_async`. Whichever runs first computes every row,
  and the other finds 0, so a step's `RefreshOutcome` can describe the empty
  job. Only the bulk step turns it off (`add_function_column(auto_refresh=False)`);
  every other step here still races. `auto_refresh_enabled=False` stops the
  bind-time job too: confirmed at 10k rows.
- **Executor processes share pid 1.** Every executor process sees itself as
  pid 1 in its sandbox, so `host/pid` does not identify an instance.
- **Struct binding refresh** — `fineweb-text-stats` refreshes through
  `word_count`; are all four siblings filled? The step logs per-column NULL
  counts and refreshes a still-all-NULL sibling by name.
- **Environment bake time** — first `fineweb-embed`/`embed` registration
  (torch + sentence-transformers / open_clip) against `register_timeout_min`
  (45 minutes by default).
- **`rows_failed` semantics** — `demo-errors`: does the job fail after 3 attempts,
  how long does that take, does `job.failure()` carry the Python exception text?
- **Raw job states** — the SDK normalizes to running/finished/failed/cancelled;
  `uv run jobs --all` shows anything that leaks through (`created`, `claim`…).
- **Worker model-cache persistence** — the caches sit under `/run/lance/work`, the
  sandbox's only writable path (`/tmp` is read-only; see lancedb ENT-3331). Is the
  model re-downloaded per worker
  process? (Watch first-row latency in `jobs tail`.)
- **Field metadata on remote schemas** — the app and `stats` mark computed columns
  from `computed_column.*` field metadata; if the REST schema drops it the ƒ
  markers silently disappear.
- **`count_rows("\`col\` IS NULL")` on Function columns** and on `list<struct>`.
- **Catalog env** — `functions describe` shows each Function's `env` in
  plaintext (the model cache paths), which is why no credential goes there. The
  OpenAI key is a Secret; check that `describe` shows only the binding.

## Development

```bash
make check        # ruff lint + format check + pytest (90% coverage gate)
make run          # the Streamlit app (uv run app)
make typecheck    # ty (preview, informational)
```

Tests are offline: the real `lancedb` package packages every Function (so the
packaging constraints are enforced in CI), the shipped source of the pure
Functions is executed in a fresh namespace exactly as a worker would, and the
connection/table/job/catalog boundary is faked in `tests/_fakes.py`.

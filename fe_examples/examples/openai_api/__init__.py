"""OpenAI API features (optional): Functions that call OpenAI from the worker.

Only these steps need an OpenAI account; the rest of the repository, and
``make check``, run without one. The key is stored once by ``openai-setup`` as
a LanceDB Secret and reaches workers through the Secret binding, never through
``env=``, which the catalog stores in plaintext.

Every feature step copies at most ``--rows`` rows of a shared table into its
own ``openai_*`` table on the first run and binds there, so the shared tables
stay clean and a refresh can never send more than that copy. Rows sent to
these Functions leave the cluster.

The subpackage is ``openai_api`` rather than ``openai`` so that ``import
openai`` inside a Function body always means the SDK.

Order: **openai-setup** first; then **openai-moderate** and **openai-rate**
(after fineweb-sample), **openai-embed** and **openai-classify** (after
ingest-products). The bulk example stands alone: **openai-bulk-ingest**, then
**openai-bulk-embed**, then **openai-bulk-report**.
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.openai_api import (
    bulk,
    bulk_report,
    classify,
    embed,
    moderate,
    rate,
    setup,
)

_HELP = COMMON_HELP | {
    "table_name": "The openai_* copy the Function binds to (before the table_prefix).",
    "source_table": "Shared table copied into table_name on the first run.",
    "models": "Comma-separated model IDs the probe checks the key can list.",
    "rows": "At most this many rows are copied, so at most this many are sent to OpenAI.",
    "reset": "Copy source_table again, replacing table_name and its OpenAI columns.",
    "model": "OpenAI model ID for this binding (blank = the Function's default).",
    "max_concurrency": "Requests in flight per Function instance (0 = 4).",
    "dim": "Embedding width sent as `dimensions` (0 = 1536). A new width is a new Function version.",
    "query_text": (
        "Query for the similarity demo, embedded on this machine (needs the "
        "[openai] extra and OPENAI_API_KEY). Blank = row 0's own vector."
    ),
    "hf_dataset": "Hugging Face dataset streamed into the table.",
    "hf_subset": "Dataset subset (config name).",
    "min_tokens": "Keep documents with at least this many tokens (the dataset's own count).",
    "max_tokens": "Keep documents with at most this many tokens (the dataset's own count).",
    "batch_size": "Rows per record batch written to the table.",
    "report_dir": "Directory for run files and PDF reports (gitignored).",
    "instances": (
        "Workers to share the OpenAI rate limit between (0 = the most recent "
        "refresh jobs' worker count, else 5). One executor process per worker."
    ),
    "tpm": (
        "Account tokens per minute for text-embedding-3-small (0 = learn it from "
        "OpenAI's headers; set it to use less than the account allows)."
    ),
    "rpm": "Account requests per minute (0 = learn it from OpenAI's headers).",
    "run_json": "Run file to render (blank = the newest in report_dir).",
    "out_pdf": "PDF to write (blank = the run file's path with .pdf).",
}

_FINEWEB = "run fineweb-sample and openai-setup first"
_PRODUCTS = "run ingest-products and openai-setup first"

SETUP = Step(
    key="openai-setup",
    title="Store the OpenAI key and probe the worker",
    description=(
        "Store `OPENAI_API_KEY` from your shell as the LanceDB Secret "
        "`openai_api_key` (rotated if it exists; never logged), then refresh a "
        "one-row `openai_probe` table with a Function bound to that Secret. The "
        "probe calls the free `models.list()` and reports `reachable` and "
        "`status`: whether the key reached the worker, and whether the worker "
        "reached api.openai.com. Without `OPENAI_API_KEY` set, the stored "
        "Secret is used."
    ),
    run=setup.run,
    requires="OPENAI_API_KEY in your shell the first time",
    params=params_from_signature(setup.run, help=_HELP),
)

MODERATE = Step(
    key="openai-moderate",
    title="Moderation scores on fineweb (free)",
    description=(
        "Copy at most `--rows` rows of `fineweb_sample` into `openai_fineweb` and "
        "fill moderation columns from omni-moderation-latest: `mod_flagged`, the "
        "top category and its score, 13 category scores and `mod_status`. "
        "Reports the flagged rate per category. Moderations are free."
    ),
    run=moderate.run,
    requires=_FINEWEB,
    params=params_from_signature(moderate.run, help=_HELP, bounds={"rows": (1, None)}),
)

RATE = Step(
    key="openai-rate",
    title="Decisions: educational score on fineweb",
    description=(
        "Ask the Decisions API (gpt-6-luna) three questions per page of "
        "`openai_fineweb`: an `edu_score` on FineWeb-Edu's 0-5 scale with its "
        "confidence, and the probabilities `p_code` and `p_advert`. Reports the "
        "Spearman rank correlation with the dataset's own `score`. Paid: logs "
        "an estimate first (about $0.03 for 200 rows)."
    ),
    run=rate.run,
    requires=_FINEWEB,
    params=params_from_signature(
        rate.run, help=_HELP, bounds={"rows": (1, None), "max_concurrency": (0, None)}
    ),
)

EMBED = Step(
    key="openai-embed",
    title="OpenAI embeddings on products",
    description=(
        "Copy at most `--rows` products into `openai_products` and fill "
        "`openai_embedding` from text-embedding-3-small (1536-d, or `--dim`), "
        "then run a similarity search. A hosted alternative to the MiniLM "
        "Function: no GPU, no torch. Paid: well under $0.001 for 200 rows."
    ),
    run=embed.run,
    requires=_PRODUCTS,
    params=params_from_signature(
        embed.run, help=_HELP, bounds={"rows": (1, None), "dim": (0, None)}
    ),
)

CLASSIFY = Step(
    key="openai-classify",
    title="Decisions: category, price tier, outdoor",
    description=(
        "Ask the Decisions API three questions per product of "
        "`openai_products`: `predicted_category` and `price_tier` with their "
        "confidences, and the probability `p_outdoor`. Reports category "
        "accuracy and calibration (accuracy per confidence band) against the "
        "catalog's `category`. Paid: about $0.01 for 200 rows."
    ),
    run=classify.run,
    requires=_PRODUCTS,
    params=params_from_signature(
        classify.run,
        help=_HELP,
        bounds={"rows": (1, None), "max_concurrency": (0, None)},
    ),
)

_BULK_INGEST_HELP = _HELP | {
    "table_name": "Plain table the documents are written to (replaced on every run).",
}
_BULK_EMBED_HELP = _HELP | {
    "source_table": "What openai-bulk-ingest wrote; copied into table_name on every run.",
    "table_name": (
        "Replaced on every run with a fresh copy of source_table, then bound "
        "(automatic refresh off) and refreshed."
    ),
}

BULK_INGEST = Step(
    key="openai-bulk-ingest",
    title="Bulk: stream FineWeb-Edu into a table",
    description=(
        "Stream up to 100,000 FineWeb-Edu documents (default 10,000) from Hugging "
        "Face into `openai_bulk_text` (`id`, `url`, `text`, `language`, "
        "`source_token_count`), replacing it if it exists. Records the ingest "
        "timing in `reports/openai_bulk/` for the run report. Ingest once: "
        "every openai-bulk-embed run works on its own fresh copy."
    ),
    run=bulk.ingest_run,
    params=params_from_signature(
        bulk.ingest_run,
        help=_BULK_INGEST_HELP,
        bounds={"rows": (1, bulk.MAX_ROWS), "batch_size": (1, None)},
    ),
)

BULK_EMBED = Step(
    key="openai-bulk-embed",
    title="Bulk: OpenAI embeddings sized to the cluster",
    description=(
        "Replace `openai_bulk_embed` with a fresh copy of `openai_bulk_text`, "
        "bind it with automatic refresh off, and embed it with "
        "text-embedding-3-small: `embedding`, the "
        "derived `token_count` (cl100k, via tiktoken), `embed_status` and "
        "per-batch diagnostics. Sizes the refresh to the cluster (rows per call, "
        "one executor process per worker) and shares the account's OpenAI rate "
        "limit between the instances, packing each request up to 2048 inputs and "
        "300k tokens. Writes a run file with the job's scheduling timeline, "
        "every split and every batch. Paid: about $0.14 for 10,000 rows."
    ),
    run=bulk.embed_run,
    requires="run openai-setup and openai-bulk-ingest first",
    params=params_from_signature(
        bulk.embed_run,
        help=_BULK_EMBED_HELP,
        bounds={
            "dim": (0, None),
            "instances": (0, None),
            "tpm": (0, None),
            "rpm": (0, None),
            "max_concurrency": (0, None),
        },
    ),
)

BULK_REPORT = Step(
    key="openai-bulk-report",
    title="Bulk: one-page PDF report of a run",
    description=(
        "Render an `openai-bulk-embed` run file as a one-page PDF: headline "
        "numbers, the job's scheduling phases, every Function call per "
        "instance, tokens per minute against the rate limit, the token "
        "distribution and batch statistics. Offline; needs the [report] extra."
    ),
    run=bulk_report.report_run,
    requires="run openai-bulk-embed first",
    params=params_from_signature(bulk_report.report_run, help=_HELP),
)

EXAMPLE = Example(
    name="openai",
    title="OpenAI API features (optional)",
    description=(
        "Functions that call the OpenAI API from the worker, with the key "
        "delivered as a LanceDB Secret: moderation, embeddings, and Decisions "
        "(classification and scoring as probabilities). Needs an OpenAI "
        "account; nothing else in the repository does. Rows sent to these "
        "Functions leave the cluster.\n\nOrder: **openai-setup** first; then "
        "**openai-moderate** / **openai-rate** (after fineweb-sample) and "
        "**openai-embed** / **openai-classify** (after ingest-products). Bulk: "
        "**openai-bulk-ingest** → **openai-bulk-embed** → **openai-bulk-report**."
    ),
    modality="text",
    steps=(
        SETUP,
        MODERATE,
        RATE,
        EMBED,
        CLASSIFY,
        BULK_INGEST,
        BULK_EMBED,
        BULK_REPORT,
    ),
)

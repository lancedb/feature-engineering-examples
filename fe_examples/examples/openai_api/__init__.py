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
from fe_examples.examples.openai_api.common import (
    FINEWEB_SOURCE,
    FINEWEB_TABLE,
    PRODUCTS_SOURCE,
    PRODUCTS_TABLE,
)

_HELP = COMMON_HELP | {
    "models": "Comma-separated model IDs the probe checks the key can list.",
    "rows": "At most this many rows are copied, so at most this many are sent to OpenAI.",
    "reset": (
        "Copy the source table again, replacing the openai_* copy and every OpenAI "
        "column on it, including those of the other step that shares it."
    ),
    "model": (
        "OpenAI model ID for this binding (blank = the Function's default). Fixed "
        "once the column exists: another one needs --reset."
    ),
    "max_concurrency": (
        "Requests in flight per Function instance (0 = 4). Fixed once the column "
        "exists: another value needs --reset."
    ),
    "dim": "Embedding width sent as `dimensions` (0 = 1536). A new width is a new Function version.",
    "query_text": (
        "Query for the similarity demo, embedded on this machine (needs the "
        "[openai] extra and OPENAI_API_KEY). Blank = the first embedded row's own vector."
    ),
    "instances": (
        "Workers to share the OpenAI rate limit between (0 = the most recent "
        "refresh jobs' worker count, else 5). One executor process per worker. "
        "It sets each one's share, not how many the server launches: if it "
        "launches more, together they can exceed the limit and meet 429s."
    ),
    "tpm": (
        "Account tokens per minute for text-embedding-3-small (0 = learn it from "
        "OpenAI's headers; set it to use less than the account allows)."
    ),
    "rpm": "Account requests per minute (0 = learn it from OpenAI's headers).",
    "run_json": (
        "Run file to render (blank = the newest in reports/openai_bulk). The PDF "
        "is written beside it."
    ),
}

_FINEWEB = "run fineweb-sample and openai-setup first"
_PRODUCTS = "run ingest-products and openai-setup first"

SETUP = Step(
    key="openai-setup",
    label="Setup",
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
    requires=(
        "the first time, export OPENAI_API_KEY in the shell that starts the "
        "app (or the CLI)"
    ),
    tables=(setup.TABLE,),
    params=params_from_signature(setup.run, help=_HELP),
)

MODERATE = Step(
    key="openai-moderate",
    label="Moderate",
    title="Moderation scores on FineWeb-Edu (free)",
    description=(
        "Copy up to `rows` rows of `fineweb_sample` into `openai_fineweb` and "
        "fill moderation columns from omni-moderation-latest: `mod_flagged`, the "
        "top category and its score, 13 category scores and `mod_status`. "
        "Reports the flagged rate per category. Moderations are free."
    ),
    run=moderate.run,
    requires=_FINEWEB,
    tables=(FINEWEB_SOURCE, FINEWEB_TABLE),
    params=params_from_signature(moderate.run, help=_HELP, bounds={"rows": (1, None)}),
)

RATE = Step(
    key="openai-rate",
    label="Rate",
    title="Decisions: educational score on FineWeb-Edu",
    description=(
        "Ask the Decisions API (gpt-6-luna) three questions per page of "
        "`openai_fineweb`: an `edu_score` on FineWeb-Edu's 0-5 scale with its "
        "confidence, and the probabilities `p_code` and `p_advert`. Reports the "
        "Spearman rank correlation with the dataset's own `score`. Paid: logs "
        "an estimate first (about $0.03 for 200 rows)."
    ),
    run=rate.run,
    requires=_FINEWEB,
    tables=(FINEWEB_SOURCE, FINEWEB_TABLE),
    params=params_from_signature(
        rate.run, help=_HELP, bounds={"rows": (1, None), "max_concurrency": (0, None)}
    ),
)

EMBED = Step(
    key="openai-embed",
    label="Embed",
    title="OpenAI embeddings on products",
    description=(
        "Copy up to `rows` products into `openai_products` and fill "
        "`openai_embedding` from text-embedding-3-small (1536-d unless `dim` is "
        "set), "
        "then run a similarity search. A hosted alternative to the MiniLM "
        "Function: no GPU, no torch. Paid: well under $0.001 for 200 rows."
    ),
    run=embed.run,
    requires=_PRODUCTS,
    tables=(PRODUCTS_SOURCE, PRODUCTS_TABLE),
    params=params_from_signature(
        embed.run, help=_HELP, bounds={"rows": (1, None), "dim": (0, None)}
    ),
)

CLASSIFY = Step(
    key="openai-classify",
    label="Classify",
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
    tables=(PRODUCTS_SOURCE, PRODUCTS_TABLE),
    params=params_from_signature(
        classify.run,
        help=_HELP,
        bounds={"rows": (1, None), "max_concurrency": (0, None)},
    ),
)

BULK_INGEST = Step(
    key="openai-bulk-ingest",
    label="Bulk ingest",
    title="Bulk: stream FineWeb-Edu into a table",
    description=(
        "Stream up to 100,000 FineWeb-Edu documents (default 10,000) from Hugging "
        "Face into `openai_bulk_text` (`id`, `url`, `text`, `language`, "
        "`source_token_count`), replacing it if it exists. Records the ingest "
        "timing in `reports/openai_bulk/` for the run report. Ingest once: "
        "every openai-bulk-embed run works on its own fresh copy."
    ),
    run=bulk.ingest_run,
    tables=(bulk.TABLE,),
    params=params_from_signature(
        bulk.ingest_run,
        help=_HELP,
        bounds={"rows": (1, bulk.MAX_ROWS)},
    ),
)

BULK_EMBED = Step(
    key="openai-bulk-embed",
    label="Bulk embed",
    title="Bulk: OpenAI embeddings sized to the cluster",
    description=(
        "Replace `openai_bulk_embed` with a fresh copy of `openai_bulk_text`, "
        "bind it with automatic refresh off, and embed it with "
        "text-embedding-3-small: `embedding`, the "
        "derived `token_count` (cl100k, via tiktoken), `embed_status` and "
        "per-batch diagnostics. Sizes the refresh to the cluster (rows per call, "
        "one executor process per worker) and shares the account's OpenAI rate "
        "limit between the instances, packing each request up to 2048 inputs and "
        "300k tokens, or the instance's share of the limit if that is less. Writes a run file with the job's scheduling timeline, "
        "every split and every batch. Paid: about $0.14 for 10,000 rows."
    ),
    run=bulk.embed_run,
    requires="run openai-setup and openai-bulk-ingest first",
    tables=(bulk.TABLE, bulk.EMBED_TABLE),
    params=params_from_signature(
        bulk.embed_run,
        # Every run embeds a fresh copy, so neither is fixed: no --reset here.
        help=_HELP
        | {
            "model": "OpenAI model ID (blank = the Function's default).",
            "max_concurrency": "Requests in flight per Function instance (0 = 4).",
        },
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
    label="Bulk report",
    title="Bulk: one-page PDF report of a run",
    description=(
        "Render a run file from openai-bulk-embed as a one-page PDF: headline "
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
    title="Features from the OpenAI API (optional)",
    description=(
        "Functions that call the OpenAI API from the worker, with the key "
        "stored as a LanceDB Secret: moderation, embeddings and Decisions "
        "(classification and scoring as probabilities). Only this example needs "
        "an OpenAI account. Rows sent to these Functions leave the cluster."
        "\n\nRun step 1 first. Steps 2 and 3 read the FineWeb-Edu sample and "
        "steps 4 and 5 read the product catalog. Steps 6 to 8 are a separate "
        "bulk-embedding run."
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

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
ingest-products).
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.openai_api import classify, embed, moderate, rate, setup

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
        "**openai-embed** / **openai-classify** (after ingest-products)."
    ),
    modality="text",
    steps=(SETUP, MODERATE, RATE, EMBED, CLASSIFY),
)

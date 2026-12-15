"""Text workflow — MiniLM embeddings as a Function column on a product catalog.

Seed a synthetic product catalog, then fill an ``embedding`` column with the
shared MiniLM Function and search it semantically. In Geneva this was a
**materialized view** whose projection carried a batch UDF; Feature Engineering
V2 has no view-hosted Functions, so the embedding is a registered Function
column on the table itself, refreshed incrementally.

Order: **ingest-products -> embed-products**.
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.text import embed, ingest

_HELP = COMMON_HELP | {
    "rows": "Products to generate.",
    "overwrite": (
        "Replace the catalog (default). Off = append new products to it, so "
        "embed-products fills only the added rows."
    ),
    "model_id": "Sentence-transformers checkpoint (blank = all-MiniLM-L6-v2).",
    "dim": "The model's embedding width (0 = 384, MiniLM's). Set it with a model of another width: the Function refuses a mismatch.",
    "query_text": (
        "Query for the semantic search demo (needs the [search] extra; falls "
        "back to row-0 similarity without it). Blank = row-0 similarity."
    ),
}

INGEST = Step(
    key="ingest-products",
    label="Seed catalog",
    title="Seed a synthetic product catalog",
    description=(
        "Seed a `products` table with synthetic catalog rows — `product_id`, "
        "`title`, `description`, `category`, `word_count`. The rows are generated "
        "on the client from per-category vocabularies (no dataset download, no "
        "credentials), so descriptions in different categories are genuinely far "
        "apart in embedding space. Turn overwrite off to append instead of "
        "replacing, which gives the incremental refresh new rows to pick up."
    ),
    run=ingest.run,
    tables=(ingest.TABLE,),
    params=params_from_signature(ingest.run, help=_HELP, bounds={"rows": (1, None)}),
)

EMBED = Step(
    key="embed-products",
    label="Embed",
    title="MiniLM embeddings on descriptions",
    description=(
        "Register the shared MiniLM Function (all-MiniLM-L6-v2, 384-d, "
        "L2-normalized) bound to `description` and fill an `embedding` column, "
        "then run a semantic search. The refresh only computes NULL rows, so "
        "re-running after ingest-products with overwrite off embeds just the "
        "new products."
    ),
    run=embed.run,
    gpu=True,
    requires="run ingest-products first",
    tables=(ingest.TABLE,),
    params=params_from_signature(embed.run, help=_HELP, bounds={"dim": (0, None)}),
)

EXAMPLE = Example(
    name="text",
    title="Semantic search on a product catalog",
    description=(
        "Seed a synthetic product catalog, then fill an `embedding` column with "
        "the MiniLM Function and search it semantically. The refresh fills only "
        "empty rows, so products appended later are embedded on the next run."
    ),
    modality="text",
    steps=(INGEST, EMBED),
)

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
    "seed": "RNG seed — the same seed yields the same catalog.",
    "overwrite": (
        "Drop the table first (default). Off = append the new rows to the "
        "existing catalog, renumbering product_id from its row count."
    ),
    "input_column": "Text column to embed.",
    "output_column": "Vector column the Function fills.",
    "model_id": "Sentence-transformers checkpoint (blank = all-MiniLM-L6-v2).",
    "dim": "Embedding width of the model (0 = the MiniLM default, 384).",
    "query_text": (
        "Query for the semantic search demo (needs the [search] extra; falls "
        "back to row-0 similarity without it). Blank = row-0 similarity."
    ),
}

INGEST = Step(
    key="ingest-products",
    title="Seed a synthetic product catalog",
    description=(
        "Seed a `products` table with synthetic catalog rows — `product_id`, "
        "`title`, `description`, `category`, `word_count`. The rows are generated "
        "on the client from per-category vocabularies (no dataset download, no "
        "credentials), so descriptions in different categories are genuinely far "
        "apart in embedding space. `--no-overwrite` appends instead of replacing, "
        "to give the incremental refresh new rows to pick up."
    ),
    run=ingest.run,
    params=params_from_signature(
        ingest.run, help=_HELP, bounds={"rows": (1, None), "frag_size": (1, None)}
    ),
)

EMBED = Step(
    key="embed-products",
    title="MiniLM embeddings on descriptions",
    description=(
        "Register the shared MiniLM Function (all-MiniLM-L6-v2, 384-d, "
        "L2-normalized) bound to `description` and fill an `embedding` column, "
        "then run a semantic search. This replaces the Geneva materialized view: "
        "the vectors live on the catalog table as a Function column, and because "
        "the refresh only computes NULL rows, re-running after "
        "`ingest-products --no-overwrite` embeds just the new products."
    ),
    run=embed.run,
    gpu=True,
    requires="run ingest-products first",
    params=params_from_signature(embed.run, help=_HELP, bounds={"dim": (0, None)}),
)

EXAMPLE = Example(
    name="text",
    title="Text embeddings on a product catalog",
    description=(
        "Seed a synthetic product catalog, then fill an `embedding` column with "
        "the MiniLM Function and search it semantically. Replaces Geneva's "
        "materialized-view path with an incrementally refreshed Function "
        "column.\n\nOrder: **ingest-products -> embed-products**."
    ),
    modality="text",
    steps=(INGEST, EMBED),
)

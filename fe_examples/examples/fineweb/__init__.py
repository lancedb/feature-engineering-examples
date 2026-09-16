"""fineweb-edu text features — the first thing to run against a new cluster.

Samples the preloaded ``fineweb_edu`` table into a prefixed table, then adds
features three ways: SQL computed columns, a pure-Python struct Function, and a
model Function (MiniLM embeddings). Nothing here writes to ``fineweb_edu``.
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.fineweb import embed, sample, sql_features, text_stats

_HELP = COMMON_HELP | {
    "rows": "Rows to sample from the shared fineweb_edu table.",
    "where": "SQL filter applied while sampling (bounds document length).",
    "page_size": "Rows per page while copying.",
    "dim": "Embedding width of the model (0 = the MiniLM default, 384).",
}

SAMPLE = Step(
    key="fineweb-sample",
    title="Sample fineweb-edu",
    description=(
        "Copy a bounded sample of the shared `fineweb_edu` table into a prefixed "
        "table (default `fe_examples_fineweb_sample`). Every later step works on "
        "the copy; the shared table is never mutated."
    ),
    run=sample.run,
    params=params_from_signature(sample.run, help=_HELP, bounds={"rows": (1, None)}),
)

SQL_FEATURES = Step(
    key="fineweb-sql-features",
    title="SQL computed columns",
    description=(
        "Declare `char_count`, `tokens_per_kchar` and `is_long` as SQL computed "
        "columns and refresh them — the cheapest job the cluster can run. Must "
        "run before any Function column is added to the table."
    ),
    run=sql_features.run,
    requires="run fineweb-sample first",
    params=params_from_signature(sql_features.run, help=_HELP),
)

TEXT_STATS = Step(
    key="fineweb-text-stats",
    title="Text stats Function",
    description=(
        "Register a pure-Python Function returning a struct "
        "(`word_count`, `sentence_count`, `avg_word_len`, `type_token_ratio`) "
        "and expand it into sibling columns. Declares the SQL columns first if "
        "they are missing."
    ),
    run=text_stats.run,
    requires="run fineweb-sample first",
    params=params_from_signature(text_stats.run, help=_HELP),
)

EMBED = Step(
    key="fineweb-embed",
    title="MiniLM embeddings",
    description=(
        "Register the MiniLM sentence-embedding Function (torch on the worker) "
        "and fill an `embedding` column, then run a nearest-neighbour demo. A "
        "second Function column on the same table is server-decided: on refusal "
        "the table is cloned to `<table>__embedding`."
    ),
    run=embed.run,
    gpu=True,
    requires="run fineweb-sample first",
    params=params_from_signature(embed.run, help=_HELP),
)

EXAMPLE = Example(
    name="fineweb",
    title="fineweb-edu text features",
    description=(
        "Sample the preloaded fineweb-edu corpus, then add features with SQL "
        "computed columns, a pure-Python struct Function, and MiniLM embeddings.\n\n"
        "Start with **Sample fineweb-edu**, then **SQL computed columns**, then "
        "either Function step."
    ),
    modality="text",
    steps=(SAMPLE, SQL_FEATURES, TEXT_STATS, EMBED),
)

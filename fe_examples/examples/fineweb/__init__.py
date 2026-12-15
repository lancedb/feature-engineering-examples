"""fineweb-edu text features — the first thing to run against a new cluster.

Streams a sample of FineWeb-Edu from Hugging Face into a prefixed table, then
adds features three ways: SQL computed columns, a pure-Python struct Function,
and a model Function (MiniLM embeddings).
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.fineweb import embed, sample, sql_features, text_stats

_HELP = COMMON_HELP | {
    "rows": "Rows to sample from FineWeb-Edu (documents of 200-2,000 tokens).",
    "model_id": "Sentence-transformers model the Function loads (blank = all-MiniLM-L6-v2).",
    "dim": "The model's embedding width (0 = 384, MiniLM's). Set it with a model of another width: the Function refuses a mismatch.",
}

SAMPLE = Step(
    key="fineweb-sample",
    label="Sample data",
    title="Sample FineWeb-Edu",
    description=(
        "Stream a bounded sample of FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, "
        "subset `sample-10BT`) from Hugging Face into `fineweb_sample`, replacing "
        "it. Every later step works on that table."
    ),
    run=sample.run,
    tables=(sample.TABLE,),
    params=params_from_signature(sample.run, help=_HELP, bounds={"rows": (1, None)}),
)

SQL_FEATURES = Step(
    key="fineweb-sql-features",
    label="SQL columns",
    title="SQL computed columns",
    description=(
        "Declare `char_count`, `tokens_per_kchar` and `is_long` as SQL computed "
        "columns and refresh them — the cheapest job the cluster can run. Must "
        "run before any Function column is added to the table."
    ),
    run=sql_features.run,
    requires="run fineweb-sample first",
    tables=(sample.TABLE,),
    params=params_from_signature(sql_features.run, help=_HELP),
)

TEXT_STATS = Step(
    key="fineweb-text-stats",
    label="Text stats",
    title="Text stats Function",
    description=(
        "Register a pure-Python Function returning a struct "
        "(`word_count`, `sentence_count`, `avg_word_len`, `type_token_ratio`) "
        "and expand it into sibling columns. Declares the SQL columns first if "
        "they are missing and can still go first (no Function column yet)."
    ),
    run=text_stats.run,
    requires="run fineweb-sample first",
    tables=(sample.TABLE,),
    params=params_from_signature(text_stats.run, help=_HELP),
)

EMBED = Step(
    key="fineweb-embed",
    label="Embed",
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
    tables=(sample.TABLE,),
    params=params_from_signature(embed.run, help=_HELP, bounds={"dim": (0, None)}),
)

EXAMPLE = Example(
    name="fineweb",
    title="Text features on a FineWeb-Edu sample",
    description=(
        "Sample FineWeb-Edu from Hugging Face, then add features three ways: SQL "
        "computed columns, a pure-Python struct Function and MiniLM embeddings."
        "\n\nStart with step 1. Run step 2 before steps 3 and 4: SQL columns "
        "can't be added once the table has a Function column."
    ),
    modality="text",
    steps=(SAMPLE, SQL_FEATURES, TEXT_STATS, EMBED),
)

"""A pure-Python struct Function over ``text`` and the step that binds it.

Demonstrates a named-struct output expanding into sibling columns, and a
Function that needs no pip packages at all.
"""

from __future__ import annotations

import logging
from typing import Any

import pyarrow as pa

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.functions import package_udf
from fe_examples.core.refresh import add_function_column
from fe_examples.core.tables import computed_columns
from fe_examples.core.types import input_schema, nullable_input, struct_out
from fe_examples.examples.fineweb.sample import TABLE, TEXT_COLUMN
from fe_examples.examples.fineweb.sql_features import SQL_FEATURES

logger = logging.getLogger(__name__)

STATS_FIELDS = ("word_count", "sentence_count", "avg_word_len", "type_token_ratio")


def text_stats(text: str) -> dict:
    """Word/sentence counts, mean word length and type-token ratio of ``text``."""
    import re

    if text is None:
        return {
            "word_count": 0,
            "sentence_count": 0,
            "avg_word_len": 0.0,
            "type_token_ratio": 0.0,
        }
    words = re.findall(r"[A-Za-z0-9']+", str(text))
    sentences = [s for s in re.split(r"[.!?]+", str(text)) if s.strip()]
    n = len(words)
    avg = sum(len(w) for w in words) / n if n else 0.0
    ttr = len({w.lower() for w in words}) / n if n else 0.0
    return {
        "word_count": n,
        "sentence_count": len(sentences),
        "avg_word_len": float(avg),
        "type_token_ratio": float(ttr),
    }


def build_text_stats_udf(cfg: Any):
    return package_udf(
        text_stats,
        cfg=cfg,
        name="text_stats",
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=struct_out(
            word_count=pa.int64(),
            sentence_count=pa.int64(),
            avg_word_len=pa.float64(),
            type_token_ratio=pa.float64(),
        ),
        gpu=False,  # CPU work: never takes the config's GPU marker
    )


def run(cfg: Config) -> None:
    """Declare the SQL columns if they can still go first, then the stats Function.

    SQL columns cannot be added once a Function column exists. This Function
    does not need them, so after another Function step (fineweb-embed) it
    goes ahead without them.
    """
    conn = connect(cfg)
    target = cfg.table(TABLE)
    schema = conn.open_table(target).schema
    first: dict[str, str] | None = SQL_FEATURES
    bound = any(c.kind == "function" for c in computed_columns(schema).values())
    if bound and not set(SQL_FEATURES) <= set(schema.names):
        logger.warning(
            "%s already has a Function column, so the SQL columns %s can no longer "
            "be added (they have to come first); computing the stats without them",
            target,
            sorted(SQL_FEATURES),
        )
        first = None
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_text_stats_udf(cfg),
        inputs={"text": TEXT_COLUMN},
        output={f: f for f in STATS_FIELDS},
        computed_first=first,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    # A clone holds only the plain columns, so ask for what is there.
    names = set(table.schema.names)
    cols = [c for c in ("token_count", "char_count", *STATS_FIELDS) if c in names]
    rows = table.search().select(cols).limit(5).to_list()
    logger.info("sample (SQL vs Function features):\n%s", format_sample(rows))

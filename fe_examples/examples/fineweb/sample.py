"""Step: stream a bounded sample of FineWeb-Edu from Hugging Face into a prefixed table."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from typing import Any

import pyarrow as pa

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.tables import write_table

logger = logging.getLogger(__name__)

# The table every fineweb step works on (before the config table_prefix), and
# its text column.
TABLE = "fineweb_sample"
TEXT_COLUMN = "text"

# Where the sample comes from and which documents it keeps.
HF_DATASET = "HuggingFaceFW/fineweb-edu"
HF_SUBSET = "sample-10BT"
MIN_TOKENS = 200
MAX_TOKENS = 2000
BATCH_SIZE = 500  # rows per write

# The columns kept from each document (fineweb-edu ships more; the rest are
# dropped so the sample stays small and every column is a plain type).
SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("url", pa.string()),
        ("text", pa.string()),
        ("token_count", pa.int64()),
        ("score", pa.float64()),
        ("language", pa.string()),
    ]
)


def stream_rows(dataset: str, subset: str) -> Iterable[dict[str, Any]]:
    """Stream ``dataset``/``subset`` from Hugging Face without downloading it whole."""
    from datasets import load_dataset

    return load_dataset(dataset, name=subset, split="train", streaming=True)


def sample_batches(
    rows: Iterable[dict[str, Any]],
    *,
    limit: int,
    min_tokens: int,
    max_tokens: int,
    batch_size: int,
) -> list[pa.RecordBatch]:
    """The first ``limit`` rows with ``min_tokens <= token_count <= max_tokens``."""
    if min_tokens > max_tokens:
        raise ValueError(f"min_tokens ({min_tokens}) exceeds max_tokens ({max_tokens})")
    batches: list[pa.RecordBatch] = []
    batch: list[dict[str, Any]] = []
    total = 0
    for row in rows:
        tokens = row.get("token_count")
        if not row.get("text") or tokens is None:
            continue
        if not min_tokens <= tokens <= max_tokens:
            continue
        batch.append({name: row.get(name) for name in SCHEMA.names})
        total += 1
        if len(batch) >= batch_size:
            batches.append(pa.RecordBatch.from_pylist(batch, schema=SCHEMA))
            batch = []
        if total >= limit:
            break
    if batch:
        batches.append(pa.RecordBatch.from_pylist(batch, schema=SCHEMA))
    return batches


def run(cfg: Config, *, rows: int = 2000) -> None:
    """Replace the sample table with ``rows`` documents of FineWeb-Edu."""
    # Keep the Hugging Face cache in the working dir; must be set before
    # `datasets` is imported (inside stream_rows).
    os.environ.setdefault("HF_HOME", "./hf_cache")
    conn = connect(cfg)
    target = cfg.table(TABLE)
    logger.info(
        "sampling %d rows of %s[%s] (%d-%d tokens) -> %s",
        rows,
        HF_DATASET,
        HF_SUBSET,
        MIN_TOKENS,
        MAX_TOKENS,
        target,
    )
    batches = sample_batches(
        stream_rows(HF_DATASET, HF_SUBSET),
        limit=rows,
        min_tokens=MIN_TOKENS,
        max_tokens=MAX_TOKENS,
        batch_size=BATCH_SIZE,
    )
    if not batches:
        raise RuntimeError(
            f"no rows of {HF_DATASET}[{HF_SUBSET}] have {MIN_TOKENS}-{MAX_TOKENS} tokens"
        )
    table = write_table(conn, target, batches)
    table.checkout_latest()
    logger.info("%s has %d rows", target, table.count_rows())
    preview = (
        table.search()
        .select([c for c in SCHEMA.names if c != "url"])
        .limit(3)
        .to_list()
    )
    logger.info("sample:\n%s", format_sample(preview))

"""Step: seed a tiny table and fill ``ffmpeg_version`` through a conda-backed Function.

The only thing under test is the environment backend: the Function declares
``conda=["ffmpeg"]`` (channel ``conda-forge``) and no pip packages, and its
value is the first line of ``ffmpeg -version`` as seen on the worker.
"""

from __future__ import annotations

import logging
from collections import Counter

import pyarrow as pa

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.core.tables import write_table
from fe_examples.examples.debugging.ffmpeg_probe import build_ffmpeg_udf

logger = logging.getLogger(__name__)

TABLE = "ffmpeg_probe_demo"
OUTPUT_COLUMN = "ffmpeg_version"


def run(cfg: Config, *, rows: int = 4) -> None:
    """Re-seed the probe table, refresh ``ffmpeg_version`` on it, and log the distinct values."""
    conn = connect(cfg)
    target = cfg.table(TABLE)
    batch = pa.record_batch(
        {"id": list(range(1, rows + 1))}, schema=pa.schema([("id", pa.int64())])
    )
    write_table(conn, target, [batch])
    logger.info("seeded %d rows into %s", rows, target)

    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_ffmpeg_udf(cfg),
        inputs={"id": "id"},
        output=OUTPUT_COLUMN,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    result_rows = table.search().select(["id", OUTPUT_COLUMN]).limit(rows).to_list()
    logger.info("sample:\n%s", format_sample(result_rows))
    distinct = Counter(str(r.get(OUTPUT_COLUMN)) for r in result_rows)
    for value, count in distinct.most_common():
        logger.info("distinct %s x%d: %s", OUTPUT_COLUMN, count, value)

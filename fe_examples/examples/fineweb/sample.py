"""Step: copy a bounded sample of ``fineweb_edu`` into a prefixed table."""

from __future__ import annotations

import logging

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.tables import snapshot_table

logger = logging.getLogger(__name__)

# Columns copied when present on the source (fineweb-edu ships more; the rest
# are dropped so the sample stays small and every column is a plain type).
PREFERRED_COLUMNS = ("id", "url", "text", "token_count", "score", "language")

DEFAULT_WHERE = "token_count BETWEEN 200 AND 2000"


def pick_columns(available: list[str]) -> list[str]:
    cols = [c for c in PREFERRED_COLUMNS if c in available]
    if "text" not in cols:
        raise RuntimeError(f"source table has no `text` column (columns: {available})")
    return cols


def run(
    cfg: Config,
    *,
    table_name: str = "fineweb_sample",
    rows: int = 2000,
    where: str = DEFAULT_WHERE,
    page_size: int = 500,
    overwrite: bool = True,
    table_write_retries: int = 5,
    table_write_retry_sleep_s: float = 2.0,
) -> None:
    conn = connect(cfg)
    source = cfg.fineweb_source_table
    target = cfg.table(table_name)
    if target == source:
        raise RuntimeError("the sample must not overwrite the source table")
    src = conn.open_table(source)
    columns = pick_columns(list(src.schema.names))
    logger.info(
        "sampling %d rows of %s (%s) -> %s", rows, source, where or "no filter", target
    )
    table = snapshot_table(
        conn,
        source,
        target,
        columns=columns,
        where=where or None,
        limit=rows,
        page_size=page_size,
        overwrite=overwrite,
        retries=table_write_retries,
        sleep_s=table_write_retry_sleep_s,
    )
    table.checkout_latest()
    logger.info("%s has %d rows", target, table.count_rows())
    preview = (
        table.search().select([c for c in columns if c != "url"]).limit(3).to_list()
    )
    logger.info("sample:\n%s", format_sample(preview))

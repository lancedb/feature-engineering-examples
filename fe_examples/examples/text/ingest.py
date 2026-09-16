"""Step: seed a synthetic product catalog into a prefixed ``products`` table.

Writes ``product_id``, ``title``, ``description``, ``category`` and
``word_count`` — the plain columns the ``embed-products`` Function reads. The
catalog is generated locally (see :mod:`fe_examples.examples.text.products`),
so there is no dataset download and no credentials.
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.tables import table_exists, write_table
from fe_examples.examples.text.products import generate_products, to_batches

logger = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    table_name: str = "products",
    rows: int = 200,
    seed: int = 42,
    frag_size: int = 50,
    overwrite: bool = True,
    table_write_retries: int = 5,
    table_write_retry_sleep_s: float = 2.0,
) -> None:
    """Seed ``rows`` synthetic products into ``table_name``.

    With ``--no-overwrite`` the rows are **appended** to an existing table
    (``product_id`` renumbered from its current row count so re-running with the
    same ``--rows`` does not collide). A later ``embed-products`` then fills only
    the new rows, since the refresh is incremental.
    """
    conn = connect(cfg)
    target = cfg.table(table_name)
    products = generate_products(rows, seed=seed)
    if not overwrite and table_exists(conn, target):
        offset = int(conn.open_table(target).count_rows())
        logger.info("appending %d rows to %s after %d existing", rows, target, offset)
        products = [
            {**row, "product_id": f"prod-{offset + i:05d}"}
            for i, row in enumerate(products)
        ]
    table = write_table(
        conn,
        target,
        to_batches(products, frag_size=frag_size),
        overwrite=overwrite,
        retries=table_write_retries,
        sleep_s=table_write_retry_sleep_s,
    )
    table.checkout_latest()
    logger.info("%s has %d rows", target, table.count_rows())
    rows_preview = (
        table.search()
        .select(["product_id", "title", "category", "word_count"])
        .limit(5)
        .to_list()
    )
    logger.info("sample:\n%s", format_sample(rows_preview))

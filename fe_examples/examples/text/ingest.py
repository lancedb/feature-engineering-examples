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

# The catalog table (before the config table_prefix) and its text column.
TABLE = "products"
TEXT_COLUMN = "description"

SEED = 42  # the same seed yields the same catalog
FRAG_SIZE = 50  # rows per write


def run(cfg: Config, *, rows: int = 200, overwrite: bool = True) -> None:
    """Seed ``rows`` synthetic products into the catalog table.

    With ``--no-overwrite`` the rows are **appended** to an existing table:
    ``product_id`` is renumbered from its current row count and the generator
    is seeded from it too, so the new rows are new products rather than copies
    of the first ones. A later ``embed-products`` then fills only the new rows,
    since the refresh is incremental.
    """
    conn = connect(cfg)
    target = cfg.table(TABLE)
    offset = 0
    if not overwrite and table_exists(conn, target):
        offset = int(conn.open_table(target).count_rows())
        logger.info("appending %d rows to %s after %d existing", rows, target, offset)
    products = generate_products(rows, seed=SEED + offset)
    if offset:
        products = [
            {**row, "product_id": f"prod-{offset + i:05d}"}
            for i, row in enumerate(products)
        ]
    table = write_table(
        conn, target, to_batches(products, frag_size=FRAG_SIZE), overwrite=overwrite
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

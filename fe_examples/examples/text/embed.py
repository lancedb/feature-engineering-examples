"""Step: MiniLM embeddings of product descriptions + a semantic search demo.

Reuses the fineweb MiniLM Function (``_shared/minilm.py``), bound with
``inputs={"text": "description"}``. This replaces the Geneva materialized view:
the vectors land as a Function column on the catalog table itself, and the
refresh is incremental, so ``ingest-products --no-overwrite`` followed by this
step embeds only the rows added since.
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.minilm import (
    build_minilm_udf,
    minilm_initialization,
)
from fe_examples.examples.fineweb.embed import similarity_demo
from fe_examples.examples.text.ingest import TABLE, TEXT_COLUMN

logger = logging.getLogger(__name__)

OUTPUT_COLUMN = "embedding"

DEFAULT_QUERY = "a warm layer for hiking in cold weather"

# Shown next to the matched description in the demo.
DEMO_EXTRA_COLUMNS = ("title", "category")


def run(
    cfg: Config,
    *,
    model_id: str = "",
    dim: int = 0,
    search_demo: bool = True,
    query_text: str = DEFAULT_QUERY,
) -> None:
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(TABLE),
        udf_def=build_minilm_udf(cfg, dim=dim),
        initialization=minilm_initialization(model_id=model_id),
        inputs={"text": TEXT_COLUMN},
        output=OUTPUT_COLUMN,
    )
    logger.info("done: %s", out.summary())
    if not search_demo:
        return
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    demo = dict(
        vector_column=OUTPUT_COLUMN,
        text_column=TEXT_COLUMN,
        model_id=model_id,
        extra_columns=DEMO_EXTRA_COLUMNS,
    )
    # The default query is non-empty, so encoding it needs the [search] extra;
    # without it the demo falls back to row-to-row similarity.
    similarity_demo(table, query_text=query_text, **demo)

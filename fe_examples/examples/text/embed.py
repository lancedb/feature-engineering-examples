"""Step: MiniLM embeddings of product descriptions + a semantic search demo.

Reuses the fineweb MiniLM Function (``_shared/minilm.py``), bound with
``inputs={"text": "description"}``. This replaces the Geneva materialized view:
the vectors land as a Function column on the catalog table itself, and the
refresh is incremental, so ``ingest-products --no-overwrite`` followed by this
step embeds only the rows added since.
"""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.minilm import (
    build_minilm_udf,
    minilm_initialization,
)
from fe_examples.examples.fineweb.embed import similarity_demo

logger = logging.getLogger(__name__)

DEFAULT_QUERY = "a warm layer for hiking in cold weather"

# Shown next to the matched description in the demo.
DEMO_EXTRA_COLUMNS = ("title", "category")


def run(
    cfg: Config,
    *,
    table_name: str = "products",
    input_column: str = "description",
    output_column: str = "embedding",
    model_id: str = "",
    dim: int = 0,
    register_timeout_min: int = 45,
    refresh_timeout_min: int = 120,
    poll_s: float = 10.0,
    search_demo: bool = True,
    query_text: str = DEFAULT_QUERY,
) -> None:
    conn = connect(cfg)
    target = cfg.table(table_name)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_minilm_udf(cfg, dim=dim),
        initialization=minilm_initialization(model_id=model_id),
        inputs={"text": input_column},
        output=output_column,
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())
    if not search_demo:
        return
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    demo = dict(
        vector_column=output_column,
        text_column=input_column,
        model_id=model_id,
        extra_columns=DEMO_EXTRA_COLUMNS,
    )
    try:
        similarity_demo(table, query_text=query_text, **demo)
    except ImportError as exc:
        # The default query is non-empty, so encoding it needs the [search]
        # extra (sentence-transformers). Fall back to row-to-row similarity.
        logger.warning(
            "text query needs the [search] extra (%s); using row 0 instead", exc
        )
        similarity_demo(table, query_text="", **demo)

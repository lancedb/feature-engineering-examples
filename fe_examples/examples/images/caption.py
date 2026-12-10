"""Step: BLIP captions for every image."""

from __future__ import annotations

import logging

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.blip import blip_initialization, build_blip_udf
from fe_examples.examples.images.ingest import IMAGE_COLUMN, TABLE

logger = logging.getLogger(__name__)

OUTPUT_COLUMN = "caption"


def run(cfg: Config, *, model_id: str = "", max_new_tokens: int = 0) -> None:
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(TABLE),
        udf_def=build_blip_udf(cfg),
        initialization=blip_initialization(
            model_id=model_id, max_new_tokens=max_new_tokens
        ),
        inputs={"image": IMAGE_COLUMN},
        output=OUTPUT_COLUMN,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = (
        table.search().select(["image_id", "label", OUTPUT_COLUMN]).limit(5).to_list()
    )
    logger.info("sample:\n%s", format_sample(rows))

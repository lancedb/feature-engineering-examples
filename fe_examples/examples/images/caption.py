"""Step: BLIP captions for every image."""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.blip import blip_initialization, build_blip_udf

logger = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    table_name: str = "images",
    input_column: str = "image",
    output_column: str = "caption",
    model_id: str = "",
    max_new_tokens: int = 0,
    register_timeout_min: int = 45,
    refresh_timeout_min: int = 120,
    poll_s: float = 10.0,
) -> None:
    conn = connect(cfg)
    target = cfg.table(table_name)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_blip_udf(cfg),
        initialization=blip_initialization(
            model_id=model_id, max_new_tokens=max_new_tokens
        ),
        inputs={"image": input_column},
        output=output_column,
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = (
        table.search().select(["image_id", "label", output_column]).limit(5).to_list()
    )
    logger.info("sample:\n%s", format_sample(rows))

"""Step: expand the ``image_info`` struct Function into sibling columns."""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples.images.imageinfo import INFO_FIELDS, build_image_info_udf

logger = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    table_name: str = "images",
    input_column: str = "image",
    register_timeout_min: int = 30,
    refresh_timeout_min: int = 60,
    poll_s: float = 5.0,
) -> None:
    conn = connect(cfg)
    target = cfg.table(table_name)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_image_info_udf(cfg),
        inputs={"image": input_column},
        output={f: f for f in INFO_FIELDS},
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = table.search().select(["image_id", "label", *INFO_FIELDS]).limit(5).to_list()
    logger.info("sample:\n%s", format_sample(rows))

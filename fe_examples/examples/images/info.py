"""Step: expand the ``image_info`` struct Function into sibling columns."""

from __future__ import annotations

import logging

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples.images.imageinfo import INFO_FIELDS, build_image_info_udf
from fe_examples.examples.images.ingest import IMAGE_COLUMN, TABLE

logger = logging.getLogger(__name__)


def run(cfg: Config) -> None:
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(TABLE),
        udf_def=build_image_info_udf(cfg),
        inputs={"image": IMAGE_COLUMN},
        output={f: f for f in INFO_FIELDS},
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = table.search().select(["image_id", "label", *INFO_FIELDS]).limit(5).to_list()
    logger.info("sample:\n%s", format_sample(rows))

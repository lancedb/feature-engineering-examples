"""Step: SQL computed columns on the fineweb sample."""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_computed_columns

logger = logging.getLogger(__name__)

# DataFusion expressions over the sample's plain columns. Dict order is
# declaration (and dependency) order.
SQL_FEATURES: dict[str, str] = {
    "char_count": "length(text)",
    "tokens_per_kchar": "token_count * 1000.0 / length(text)",
    "is_long": "token_count > 1000",
}


def run(
    cfg: Config,
    *,
    table_name: str = "fineweb_sample",
    refresh_timeout_min: int = 60,
    poll_s: float = 5.0,
) -> None:
    conn = connect(cfg)
    target = cfg.table(table_name)
    outcomes = add_computed_columns(
        conn=conn,
        table_name=target,
        exprs=SQL_FEATURES,
        timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    for out in outcomes:
        logger.info("done: %s", out.summary())
    table = conn.open_table(target)
    table.checkout_latest()
    rows = table.search().select(["token_count", *SQL_FEATURES]).limit(5).to_list()
    logger.info("sample:\n%s", format_sample(rows))

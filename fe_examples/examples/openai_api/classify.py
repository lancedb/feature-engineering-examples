"""Step: Decisions on the product snapshot, checked against the catalog's categories.

Binds the ``openai_product_signals`` Function (category, price tier, an
outdoor predicate) to ``description`` on ``openai_products``, copying the
catalog first if ``openai-embed`` has not. Then reports how often
``predicted_category`` matches ``category``, overall and per confidence band:
calibration, not just accuracy.
"""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.core.types import decision_struct
from fe_examples.examples.openai_api.common import (
    PRODUCT_COLUMNS,
    STALE_REMEDY,
    ensure_snapshot,
    estimate_cost,
    openai_secrets,
    read_rows,
)
from fe_examples.examples.openai_api.decisions import (
    MAX_CHARS,
    MODEL,
    PRODUCT_QUESTIONS_JSON,
    build_product_signals_udf,
    decisions_initialization,
)
from fe_examples.examples.openai_api.reports import accuracy_by_band, status_counts

logger = logging.getLogger(__name__)

FIELDS = tuple(decision_struct(PRODUCT_QUESTIONS_JSON).names)


def run(
    cfg: Config,
    *,
    source_table: str = "products",
    table_name: str = "openai_products",
    input_column: str = "description",
    rows: int = 200,
    reset: bool = False,
    model: str = "",
    max_concurrency: int = 0,
    register_timeout_min: int = 15,
    refresh_timeout_min: int = 30,
    poll_s: float = 5.0,
) -> None:
    conn = connect(cfg)
    secrets = openai_secrets(conn, cfg)
    target = ensure_snapshot(
        conn,
        cfg,
        source_table=source_table,
        table_name=table_name,
        columns=PRODUCT_COLUMNS,
        input_column=input_column,
        rows=rows,
        reset=reset,
    )
    estimate_cost(
        conn.open_table(target),
        text_column=input_column,
        output_column=FIELDS[0],
        model=model or MODEL,
        max_chars=MAX_CHARS,
        tokens_per_row=len(PRODUCT_QUESTIONS_JSON) // 4,
    )
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_product_signals_udf(cfg),
        initialization=decisions_initialization(
            model=model, max_concurrency=max_concurrency
        ),
        inputs={"text": input_column},
        output={f: f for f in FIELDS},
        secrets=secrets,
        stale_remedy=STALE_REMEDY,
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())
    report = read_rows(conn, out.table_name, ["category", *FIELDS])
    logger.info("status: %s", status_counts(report))
    overall, bands = accuracy_by_band(
        report,
        truth="category",
        predicted="predicted_category",
        confidence="predicted_category_confidence",
    )
    if overall is None:
        logger.info("category accuracy: no answered rows yet")
        return
    logger.info("category accuracy: %.1f%%", 100 * overall)
    for label, count, accuracy in bands:
        shown = "-" if accuracy is None else f"{100 * accuracy:.1f}%"
        logger.info("  confidence %s: %4d rows, %s correct", label, count, shown)

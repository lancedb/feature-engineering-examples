"""Step: Decisions on the fineweb snapshot, compared with FineWeb-Edu's own score.

Binds the ``openai_fineweb_signals`` Function (an educational-value score on
FineWeb-Edu's 0-5 scale, plus code and advertising predicates) to ``text`` on
``openai_fineweb``, copying the sample first if ``openai-moderate`` has not.
Then reports the Spearman rank correlation between ``edu_score`` and the
dataset's ``score``. That ``score`` is itself a classifier's output, so this
is agreement with a reference, not accuracy against human labels.
"""

from __future__ import annotations

import logging

from decisions_worker import MAX_CHARS, MODEL
from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.core.types import decision_struct
from fe_examples.examples.openai_api.common import (
    FINEWEB_COLUMNS,
    FINEWEB_SOURCE,
    FINEWEB_TABLE,
    FINEWEB_TEXT,
    STALE_REMEDY,
    ensure_snapshot,
    estimate_cost,
    openai_secrets,
    read_rows,
)
from fe_examples.examples.openai_api.decisions import (
    FINEWEB_QUESTIONS_JSON,
    decisions_initialization,
    openai_fineweb_signals,
)
from fe_examples.examples.openai_api.reports import mean, spearman, status_counts

logger = logging.getLogger(__name__)

FIELDS = tuple(decision_struct(FINEWEB_QUESTIONS_JSON).names)


def run(
    cfg: Config,
    *,
    rows: int = 200,
    reset: bool = False,
    model: str = "",
    max_concurrency: int = 0,
) -> None:
    conn = connect(cfg)
    secrets = openai_secrets(conn, cfg)
    target = ensure_snapshot(
        conn,
        cfg,
        source_table=FINEWEB_SOURCE,
        table_name=FINEWEB_TABLE,
        columns=FINEWEB_COLUMNS,
        input_column=FINEWEB_TEXT,
        rows=rows,
        reset=reset,
    )
    estimate_cost(
        conn.open_table(target),
        text_column=FINEWEB_TEXT,
        output_column=FIELDS[0],
        model=model or MODEL,
        max_chars=MAX_CHARS,
        tokens_per_row=len(FINEWEB_QUESTIONS_JSON) // 4,
    )
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=openai_fineweb_signals,
        initialization=decisions_initialization(
            model=model, max_concurrency=max_concurrency
        ),
        inputs={"text": FINEWEB_TEXT},
        output={f: f for f in FIELDS},
        secrets=secrets,
        stale_remedy=STALE_REMEDY,
    )
    logger.info("done: %s", out.summary())
    report = read_rows(conn, out.table_name, ["score", *FIELDS])
    logger.info("status: %s", status_counts(report))
    rho, n = spearman(report, "score", "edu_score")
    if rho is None:
        logger.info(
            "rank correlation with FineWeb-Edu's score: not enough rows (%d)", n
        )
    else:
        logger.info(
            "rank correlation with FineWeb-Edu's score: Spearman %.3f over %d rows",
            rho,
            n,
        )
    for column in ("edu_score_confidence", "p_code", "p_advert"):
        value = mean(report, column)
        if value is not None:
            logger.info("mean %-22s %.3f", column, value)

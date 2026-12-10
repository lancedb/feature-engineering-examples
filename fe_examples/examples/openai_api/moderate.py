"""Step: Moderations scores on a snapshot of the fineweb sample (free).

Copies at most ``--rows`` rows of ``fineweb_sample`` into ``openai_fineweb``
on the first run, binds :class:`~fe_examples.examples.openai_api.moderation.
openai_moderation` to ``text``, and reports the flagged rate per category.
``openai-rate`` binds a second Function to the same copy.
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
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
from fe_examples.examples.openai_api.moderation import (
    MAX_CHARS,
    MODEL,
    MODERATION_FIELDS,
    build_moderation_udf,
    moderation_initialization,
)
from fe_examples.examples.openai_api.reports import flagged_by_category, status_counts

logger = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    rows: int = 200,
    reset: bool = False,
    model: str = "",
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
        output_column="mod_flagged",
        model=model or MODEL,
        max_chars=MAX_CHARS,
    )
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_moderation_udf(cfg),
        initialization=moderation_initialization(model=model),
        inputs={"text": FINEWEB_TEXT},
        output={f: f for f in MODERATION_FIELDS},
        secrets=secrets,
        stale_remedy=STALE_REMEDY,
    )
    logger.info("done: %s", out.summary())
    report = read_rows(
        conn, out.table_name, ["mod_status", "mod_flagged", "mod_top_category"]
    )
    scored, flagged, by_category = flagged_by_category(report)
    logger.info("status: %s", status_counts(report, "mod_status"))
    if scored:
        logger.info(
            "flagged %d of %d scored rows (%.1f%%)",
            flagged,
            scored,
            100 * flagged / scored,
        )
        for category, count in by_category:
            logger.info("  top category %-24s %d", category, count)

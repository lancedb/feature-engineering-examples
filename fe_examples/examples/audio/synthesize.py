"""Step: MMS-TTS speech waveforms on ``audio.text``.

Fills an ``audio`` column (``list<float32>`` at 16 kHz) from ``text`` with the
MMS-TTS Function. The refresh is incremental: rows whose ``audio`` is still
NULL are the only ones computed, so re-running the step is cheap.
"""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples.audio.tts import (
    SAMPLE_RATE,
    build_mms_tts_udf,
    mms_tts_initialization,
)

logger = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    table_name: str = "audio",
    input_column: str = "text",
    output_column: str = "audio",
    model_id: str = "",
    register_timeout_min: int = 45,
    refresh_timeout_min: int = 120,
    poll_s: float = 10.0,
) -> None:
    """Register the MMS-TTS Function, bind it on ``input_column``, refresh ``output_column``."""
    conn = connect(cfg)
    target = cfg.table(table_name)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_mms_tts_udf(cfg),
        initialization=mms_tts_initialization(model_id=model_id),
        inputs={"text": input_column},
        output=output_column,
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = table.search().select(["id", input_column, output_column]).limit(5).to_list()
    for row in rows:
        samples = row.get(output_column) or []
        logger.info(
            "%s %r -> %d samples (%.2f s @ %d Hz)",
            row.get("id"),
            str(row.get(input_column))[:60],
            len(samples),
            len(samples) / SAMPLE_RATE,
            SAMPLE_RATE,
        )

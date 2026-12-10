"""Step: MMS-TTS speech waveforms on ``audio.text``.

Fills an ``audio`` column (``list<float32>`` at 16 kHz) from ``text`` with the
MMS-TTS Function. The refresh is incremental: rows whose ``audio`` is still
NULL are the only ones computed, so re-running the step is cheap.
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples.audio.ingest import AUDIO_COLUMN, TABLE, TEXT_COLUMN
from fe_examples.examples.audio.tts import (
    SAMPLE_RATE,
    build_mms_tts_udf,
    mms_tts_initialization,
)

logger = logging.getLogger(__name__)


def run(cfg: Config, *, model_id: str = "") -> None:
    """Register the MMS-TTS Function, bind it on ``text``, refresh ``audio``."""
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(TABLE),
        udf_def=build_mms_tts_udf(cfg),
        initialization=mms_tts_initialization(model_id=model_id),
        inputs={"text": TEXT_COLUMN},
        output=AUDIO_COLUMN,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = table.search().select(["id", TEXT_COLUMN, AUDIO_COLUMN]).limit(5).to_list()
    for row in rows:
        samples = row.get(AUDIO_COLUMN) or []
        logger.info(
            "%s %r -> %d samples (%.2f s @ %d Hz)",
            row.get("id"),
            str(row.get(TEXT_COLUMN))[:60],
            len(samples),
            len(samples) / SAMPLE_RATE,
            SAMPLE_RATE,
        )

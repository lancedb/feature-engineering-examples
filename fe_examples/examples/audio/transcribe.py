"""Step: Whisper speech-to-text on the snapshotted waveforms.

Closes the text -> speech -> text round-trip: the ``audio`` column (copied by
``snapshot-audio`` into a plain table, because a Function cannot read another
Function's output) is transcribed into a ``transcript`` column.

The default checkpoint (``openai/whisper-large-v3-turbo``) wants a GPU; pass
``--model-id openai/whisper-tiny`` for a CPU-friendly run.
"""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.core.tables import table_exists
from fe_examples.examples.audio import snapshot as snapshot_step
from fe_examples.examples.audio.whisper import (
    build_whisper_udf,
    whisper_initialization,
)

logger = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    table_name: str = "audio_wav",
    source_table: str = "audio",
    input_column: str = "audio",
    output_column: str = "transcript",
    model_id: str = "",
    snapshot: bool = True,
    register_timeout_min: int = 45,
    refresh_timeout_min: int = 120,
    poll_s: float = 10.0,
) -> None:
    """Snapshot ``source_table`` if needed, then fill ``output_column`` with Whisper.

    With ``snapshot`` (default) and no ``table_name`` table yet, the
    ``snapshot-audio`` step runs first so the waveform is a plain input column.
    """
    conn = connect(cfg)
    target = cfg.table(table_name)
    if snapshot and not table_exists(conn, target):
        logger.info("%s does not exist; snapshotting %s first", target, source_table)
        snapshot_step.run(
            cfg,
            source_table=source_table,
            table_name=table_name,
            audio_column=input_column,
        )
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_whisper_udf(cfg),
        initialization=whisper_initialization(model_id=model_id),
        inputs={"audio": input_column},
        output=output_column,
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = table.search().select(["id", "text", output_column]).limit(5).to_list()
    logger.info("round-trip sample (text vs transcript):\n%s", format_sample(rows))

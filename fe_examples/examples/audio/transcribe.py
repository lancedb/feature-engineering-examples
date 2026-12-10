"""Step: Whisper speech-to-text on the snapshotted waveforms.

Closes the text -> speech -> text round-trip: the ``audio`` column (copied by
``snapshot-audio`` into a plain table, because a Function cannot read another
Function's output) is transcribed into a ``transcript`` column.

The default checkpoint (``openai/whisper-large-v3-turbo``) wants a GPU; pass
``--model-id openai/whisper-tiny`` for a CPU-friendly run.
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.core.tables import table_exists
from fe_examples.examples.audio import snapshot as snapshot_step
from fe_examples.examples.audio.ingest import AUDIO_COLUMN, TABLE, WAV_TABLE
from fe_examples.examples.audio.whisper import (
    build_whisper_udf,
    whisper_initialization,
)

logger = logging.getLogger(__name__)

OUTPUT_COLUMN = "transcript"

# A new Whisper version cannot bind onto the copy's transcript column, but the
# copy is cheap to make again; re-ingesting would throw the audio away.
STALE_REMEDY = (
    "Run snapshot-audio (it replaces the WAV table with a fresh copy, "
    "transcripts dropped), then this step again."
)


def warn_if_stale(conn, src: str, dst: str) -> None:
    """Say when the prompts table has waveforms its WAV copy lacks.

    The copy is made once; a later synthesize-audio (or a re-ingest) does not
    reach it, and Whisper would transcribe the old waveforms.
    """
    if not table_exists(conn, src):
        return
    where = f"{AUDIO_COLUMN} IS NOT NULL"
    have = int(conn.open_table(src).count_rows(where))
    copied = int(conn.open_table(dst).count_rows(where))
    if have != copied:
        logger.warning(
            "%s holds %d waveforms but %s now has %d: run snapshot-audio to copy "
            "them (it replaces %s, transcripts dropped), then transcribe-audio",
            dst,
            copied,
            src,
            have,
            dst,
        )


def run(cfg: Config, *, model_id: str = "", snapshot: bool = True) -> None:
    """Snapshot the prompts if needed, then fill ``transcript`` with Whisper.

    With ``snapshot`` (default) and no WAV table yet, the ``snapshot-audio``
    step runs first so the waveform is a plain input column.
    """
    conn = connect(cfg)
    target = cfg.table(WAV_TABLE)
    if snapshot and not table_exists(conn, target):
        logger.info(
            "%s does not exist; snapshotting %s first", target, cfg.table(TABLE)
        )
        snapshot_step.run(cfg)
    elif table_exists(conn, target):
        warn_if_stale(conn, cfg.table(TABLE), target)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_whisper_udf(cfg),
        initialization=whisper_initialization(model_id=model_id),
        inputs={"audio": AUDIO_COLUMN},
        output=OUTPUT_COLUMN,
        stale_remedy=STALE_REMEDY,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = table.search().select(["id", "text", OUTPUT_COLUMN]).limit(5).to_list()
    logger.info("round-trip sample (text vs transcript):\n%s", format_sample(rows))

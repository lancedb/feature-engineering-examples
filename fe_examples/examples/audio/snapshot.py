"""Step: copy the synthesized waveforms into a plain table Whisper can read.

The first Feature Engineering V2 servers blocked a Function over another
Function's output column, so the ``audio`` column produced by
``synthesize-audio`` is snapshotted into a fresh ``audio_wav`` table, where it
is an ordinary ``list<float32>`` column of the same type. The Whisper
Function then binds to that copy. Server 1.17 allows the direct chain; this
layout is kept. ``transcribe-audio`` runs this step itself
when the target table does not exist yet.
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.tables import snapshot_table
from fe_examples.examples.audio.ingest import (
    AUDIO_COLUMN,
    TABLE,
    TEXT_COLUMN,
    WAV_TABLE,
)

logger = logging.getLogger(__name__)


def run(cfg: Config) -> None:
    """Replace the WAV table with ``id``, ``text`` and ``audio`` copied from the prompts."""
    conn = connect(cfg)
    src = cfg.table(TABLE)
    dst = cfg.table(WAV_TABLE)
    if AUDIO_COLUMN not in conn.open_table(src).schema.names:
        raise RuntimeError(
            f"{src} has no {AUDIO_COLUMN!r} column yet: run synthesize-audio first"
        )
    table = snapshot_table(conn, src, dst, columns=["id", TEXT_COLUMN, AUDIO_COLUMN])
    table.checkout_latest()
    logger.info("%s has %d rows (plain copy of %s)", dst, table.count_rows(), src)

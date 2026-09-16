"""Step: copy the synthesized waveforms into a plain table Whisper can read.

A Function cannot read another Function's output column (computed-on-computed
is blocked by the server), so the ``audio`` column produced by
``synthesize-audio`` is snapshotted into a fresh table — default
``audio_wav`` — where it is an ordinary ``list<float32>`` column. The Whisper
Function then binds to that copy. ``transcribe-audio`` runs this step itself
when the target table does not exist yet.
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.tables import snapshot_table

logger = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    source_table: str = "audio",
    table_name: str = "audio_wav",
    audio_column: str = "audio",
    overwrite: bool = True,
) -> None:
    """Copy ``id``, ``text`` and ``audio_column`` from ``source_table`` into ``table_name``."""
    conn = connect(cfg)
    src = cfg.table(source_table)
    dst = cfg.table(table_name)
    table = snapshot_table(
        conn, src, dst, columns=["id", "text", audio_column], overwrite=overwrite
    )
    table.checkout_latest()
    logger.info("%s has %d rows (plain copy of %s)", dst, table.count_rows(), src)

"""Step: write the synthesized waveforms to ``.wav`` files on the client.

Reads the ``audio`` column (``list<float32>`` at 16 kHz) and writes one mono
16-bit PCM WAV per row to ``--out-dir``, named ``<id>.wav``. Uses the stdlib
``wave`` module, so it needs no extra audio dependency; the samples are pulled
back from the cluster through the query builder (``RemoteTable.to_arrow`` is
not supported).
"""

from __future__ import annotations

import logging
import wave
from pathlib import Path

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.examples.audio.ingest import AUDIO_COLUMN, TABLE
from fe_examples.examples.audio.tts import SAMPLE_RATE

logger = logging.getLogger(__name__)


def write_wav(path: Path, samples: list[float], sample_rate: int) -> None:
    """Write float samples in [-1, 1] as a mono 16-bit PCM WAV at ``sample_rate``."""
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    # Clip to guard against any out-of-range values, then scale to int16.
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)  # 16-bit
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def safe_filename(row_id: str) -> str:
    """Keep the filename filesystem-safe."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in row_id)


def run(cfg: Config, *, out_dir: str = "./audio_out", limit: int = 0) -> None:
    """Export the ``audio`` waveforms to ``<out_dir>/<id>.wav`` files.

    Reads the prompts table, whose ``audio`` column synthesize-audio fills:
    the WAV snapshot is only a copy, and an older one. ``limit=0`` exports every row; a positive value
    caps how many are written. Rows with a NULL/empty waveform (not yet
    synthesized) are skipped. The WAV rate is MMS-TTS's own: a waveform column
    carries no rate, and any other would play at the wrong speed.
    """
    conn = connect(cfg)
    target = cfg.table(TABLE)
    table = conn.open_table(target)
    table.checkout_latest()
    if AUDIO_COLUMN not in set(table.schema.names):
        raise RuntimeError(
            f"table {target!r} has no {AUDIO_COLUMN!r} column — run synthesize-audio "
            "first"
        )

    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    total = int(table.count_rows())
    want = min(limit, total) if limit and limit > 0 else total
    if want <= 0:
        logger.warning("%s has no rows to export", target)
        return
    rows = table.search().select(["id", AUDIO_COLUMN]).limit(want).to_list()

    written = 0
    skipped = 0
    for row in rows:
        samples = row.get(AUDIO_COLUMN)
        if not samples:
            skipped += 1
            continue
        row_id = str(row.get("id") or f"row-{written}")
        dest = out_path / f"{safe_filename(row_id)}.wav"
        write_wav(dest, samples, SAMPLE_RATE)
        logger.info(
            "wrote %s (%d samples, %.2f s)",
            dest,
            len(samples),
            len(samples) / SAMPLE_RATE,
        )
        written += 1

    logger.info("exported %d wav files (%d skipped) to %s", written, skipped, out_path)

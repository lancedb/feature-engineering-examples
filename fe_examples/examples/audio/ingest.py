"""Step: seed a table of text prompts for the text -> speech -> text round-trip.

Writes an ``audio`` table with ``id`` (string) and ``text`` (string) columns —
the phrases the synthesize step turns into speech. There is no external media:
the waveforms are produced downstream by the MMS-TTS Function.
"""

from __future__ import annotations

import logging

import pyarrow as pa

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.tables import write_table

logger = logging.getLogger(__name__)

# Short English prompts (well under Whisper's 30 s window) so the round-trip
# transcribes cleanly and runs quickly even on CPU.
PROMPTS: tuple[str, ...] = (
    "Hello, and welcome to LanceDB feature engineering.",
    "The quick brown fox jumps over the lazy dog.",
    "Today the sky is clear and the wind is calm.",
    "One, two, three, four, five, six, seven, eight, nine, ten.",
    "This speech was synthesized by a registered Function and transcribed back to text.",
)

SCHEMA = pa.schema([("id", pa.string()), ("text", pa.string())])


def prompt_batch(prompts: tuple[str, ...] = PROMPTS) -> pa.RecordBatch:
    """``id`` (``prompt-0``, ``prompt-1``, …) + ``text`` rows for ``prompts``."""
    return pa.record_batch(
        {
            "id": [f"prompt-{i}" for i in range(len(prompts))],
            "text": list(prompts),
        },
        schema=SCHEMA,
    )


def run(
    cfg: Config,
    *,
    table_name: str = "audio",
    overwrite: bool = True,
    table_write_retries: int = 5,
    table_write_retry_sleep_s: float = 2.0,
) -> None:
    """Seed the ``id`` + ``text`` prompts into ``cfg.table(table_name)``."""
    conn = connect(cfg)
    target = cfg.table(table_name)
    logger.info("seeding %d prompts into %s", len(PROMPTS), target)
    table = write_table(
        conn,
        target,
        [prompt_batch()],
        overwrite=overwrite,
        retries=table_write_retries,
        sleep_s=table_write_retry_sleep_s,
    )
    table.checkout_latest()
    logger.info("%s has %d rows", target, table.count_rows())
    rows = table.search().select(["id", "text"]).limit(len(PROMPTS)).to_list()
    logger.info("sample:\n%s", format_sample(rows))

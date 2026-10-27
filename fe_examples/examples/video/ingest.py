"""Step: load local video files into a ``videos`` table.

Mirrors ``pdf/ingest.py``: point ``--video-dir`` at a directory of ``*.mp4``
and each file becomes one row (``video_id`` + ``video`` bytes). Unlike the PDF
example there is no synthetic fallback — generating a video needs an encoder on
the client, which the base install does not carry — so an empty directory is an
error that says what to do.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pyarrow as pa

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.tables import write_table

logger = logging.getLogger(__name__)

VIDEO_SCHEMA = pa.schema(
    [
        pa.field("video_id", pa.string(), nullable=False),
        # Plain `binary`, not `large_binary`: 0.41 accepts large_binary in the
        # Function type grammar, but `binary` keeps the chunker's input
        # identical to the images example's `image` column.
        pa.field("video", pa.binary(), nullable=False),
    ]
)

SUFFIXES = (".mp4", ".mov", ".m4v", ".webm")


def list_videos(video_dir: str) -> list[Path]:
    """Every video file under ``video_dir``, sorted for a deterministic order."""
    if not video_dir:
        return []
    root = Path(video_dir).expanduser()
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.suffix.lower() in SUFFIXES)


def video_batches(paths: list[Path], frag_size: int = 1) -> list[pa.RecordBatch]:
    """Record batches of ``(video_id, video)``, ``frag_size`` videos each."""
    batches: list[pa.RecordBatch] = []
    rows: list[dict] = []
    for path in paths:
        rows.append({"video_id": path.stem, "video": path.read_bytes()})
        if len(rows) >= max(1, frag_size):
            batches.append(pa.RecordBatch.from_pylist(rows, schema=VIDEO_SCHEMA))
            rows = []
    if rows:
        batches.append(pa.RecordBatch.from_pylist(rows, schema=VIDEO_SCHEMA))
    return batches


def run(
    cfg: Config,
    *,
    table_name: str = "videos",
    video_dir: str = "./data/videos",
    frag_size: int = 1,
    overwrite: bool = True,
    table_write_retries: int = 5,
    table_write_retry_sleep_s: float = 2.0,
) -> None:
    """Write every video under ``video_dir`` to the table, one fragment each."""
    paths = list_videos(video_dir)
    if not paths:
        raise SystemExit(
            f"no video files in {video_dir!r}; put some *.mp4 there or pass "
            "--video-dir <directory>"
        )
    conn = connect(cfg)
    target = cfg.table(table_name)
    logger.info("loading %d videos from %s -> %s", len(paths), video_dir, target)
    table = write_table(
        conn,
        target,
        video_batches(paths, frag_size=frag_size),
        overwrite=overwrite,
        retries=table_write_retries,
        sleep_s=table_write_retry_sleep_s,
    )
    table.checkout_latest()
    logger.info("%s has %d rows", target, table.count_rows())
    rows = table.search().select(["video_id"]).limit(5).to_list()
    logger.info("sample:\n%s", format_sample(rows))

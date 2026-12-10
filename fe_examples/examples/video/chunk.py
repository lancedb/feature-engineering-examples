"""Step: expand ``videos`` into a clips table, one row per clip.

This is the step Feature Engineering V2 M1 could not express. The chunker is a
registered Function returning ``list<struct>``; putting it in the view's
``FROM`` position makes the server emit one row per element, which is the 1 → N
fan-out geneva got from ``@geneva.chunker`` + ``create_udtf_view``.

The result can be queried and searched like a table, but as a materialized
view it takes no Function columns: ``frame-embed`` builds a second view over
it with the Function call in its SELECT.
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.views import create_expanded_view
from fe_examples.examples.video.clips import build_video_clips_udf
from fe_examples.examples.video.ingest import TABLE, VIDEO_COLUMN

logger = logging.getLogger(__name__)

# The clips view this step creates (before the config table_prefix).
CLIPS_TABLE = "video_clips"
ALIAS = "clip"


def clip_projection(
    alias: str = ALIAS, source_columns: tuple[str, ...] = ("video_id",)
):
    """The view's SELECT list: source columns, then each clip's fields."""
    return [*source_columns, *(f"{alias}.{field}" for field in _CLIP_COLUMNS)]


_CLIP_COLUMNS = ("chunk_id", "start_sec", "end_sec", "clip_bytes", "frame")


def run(
    cfg: Config,
    *,
    clip_seconds: float = 0.0,
    max_clips: int = 0,
    materialized: bool = True,
) -> None:
    conn = connect(cfg)
    source = cfg.table(TABLE)
    target = cfg.table(CLIPS_TABLE)
    out = create_expanded_view(
        conn=conn,
        cfg=cfg,
        view_name=target,
        source_table=source,
        udf_def=build_video_clips_udf(
            cfg, clip_seconds=clip_seconds, max_clips=max_clips
        ),
        arguments=[VIDEO_COLUMN],
        alias=ALIAS,
        select=clip_projection(),
        materialized=materialized,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(target)
    rows = (
        table.search()
        .select(["video_id", "chunk_id", "start_sec", "end_sec"])
        .limit(5)
        .to_list()
    )
    logger.info("sample:\n%s", format_sample(rows))

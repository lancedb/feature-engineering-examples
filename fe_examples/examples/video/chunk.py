"""Step: expand ``videos`` into a clips table, one row per clip.

This is the step Feature Engineering V2 M1 could not express. The chunker is a
registered Function returning ``list<struct>``; putting it in the view's
``FROM`` position makes the server emit one row per element, which is the 1 → N
fan-out geneva got from ``@geneva.chunker`` + ``create_udtf_view``.

The result is an ordinary table, so ``frame-embed`` binds a Function column to
it directly.
"""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.views import create_expanded_view
from fe_examples.examples.video.clips import build_video_clips_udf

logger = logging.getLogger(__name__)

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
    table_name: str = "videos",
    clips_table: str = "video_clips",
    input_column: str = "video",
    clip_seconds: float = 0.0,
    max_clips: int = 0,
    materialized: bool = True,
    register_timeout_min: int = 30,
) -> None:
    conn = connect(cfg)
    source = cfg.table(table_name)
    target = cfg.table(clips_table)
    out = create_expanded_view(
        conn=conn,
        cfg=cfg,
        view_name=target,
        source_table=source,
        udf_def=build_video_clips_udf(
            cfg, clip_seconds=clip_seconds, max_clips=max_clips
        ),
        arguments=[input_column],
        alias=ALIAS,
        select=clip_projection(),
        register_timeout=timedelta(minutes=register_timeout_min),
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

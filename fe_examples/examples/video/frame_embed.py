"""Step: CLIP-embed each clip's start frame, in a view over the clips.

The clips table ``chunk-videos`` makes is a materialized view, and a
materialized view refuses Function columns of its own (server 1.17: "include
the Function call in the view's SELECT query instead"). So this step makes a
second materialized view over it, ``video_frames``, whose SELECT calls the
shared OpenCLIP Function, the one the images example binds as a column:

    CREATE MATERIALIZED VIEW video_frames AS
    SELECT video_id, chunk_id, start_sec, end_sec, frame,
           fe_examples.clip_image_embedding(frame) AS frame_embedding
    FROM video_clips

Like the clips, the embeddings stay derived: refreshing the view picks up new
clips. A SQL call passes no initialization values, so a checkpoint other than
the default is baked into its own Function version (see ``build_clip_udf``).
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.views import create_function_view
from fe_examples.examples._shared.clip import build_clip_udf
from fe_examples.examples.video.chunk import CLIPS_TABLE

logger = logging.getLogger(__name__)

# The frames view this step creates (before the config table_prefix).
FRAMES_TABLE = "video_frames"
OUTPUT_COLUMN = "frame_embedding"
# Every clip column but the clip itself, which no search needs a copy of.
FRAME_COLUMNS = ("video_id", "chunk_id", "start_sec", "end_sec", "frame")


def run(
    cfg: Config, *, model_name: str = "", pretrained: str = "", dim: int = 0
) -> None:
    """Create the frames view, embedding every clip's start frame with CLIP."""
    conn = connect(cfg)
    target = cfg.table(FRAMES_TABLE)
    out = create_function_view(
        conn=conn,
        cfg=cfg,
        view_name=target,
        source_table=cfg.table(CLIPS_TABLE),
        udf_def=build_clip_udf(
            cfg, dim=dim, model_name=model_name, pretrained=pretrained
        ),
        arguments=["frame"],
        output=OUTPUT_COLUMN,
        select=list(FRAME_COLUMNS),
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(target)
    rows = (
        table.search()
        .select(["video_id", "chunk_id", "start_sec", OUTPUT_COLUMN])
        .limit(5)
        .to_list()
    )
    logger.info("sample:\n%s", format_sample(rows))

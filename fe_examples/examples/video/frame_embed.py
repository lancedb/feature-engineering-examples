"""Step: CLIP-embed each clip's start frame.

The payoff of the view in ``chunk.py``: a materialized view is an ordinary
table, so the shared OpenCLIP Function binds to its ``frame`` column exactly as
it binds to the images example's ``image`` column. No new Function is needed —
this is the same ``build_clip_udf`` the images example registers, which is why
the frame stages were always described as "ports directly once chunking
exists".
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.clip import build_clip_udf, clip_initialization
from fe_examples.examples.video.chunk import CLIPS_TABLE

logger = logging.getLogger(__name__)

# The clips view is derived from the videos table: rebuilding it is enough.
STALE_REMEDY = (
    "Delete the clips table (uv run delete-table), then run chunk-videos and this "
    "step again."
)


def run(
    cfg: Config, *, model_name: str = "", pretrained: str = "", dim: int = 0
) -> None:
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(CLIPS_TABLE),
        udf_def=build_clip_udf(cfg, dim=dim),
        inputs={"image": "frame"},
        # The checkpoint is a constant of this binding, not of the Function
        # version: one registered version serves every checkpoint.
        initialization=clip_initialization(
            model_name=model_name, pretrained=pretrained
        ),
        output="frame_embedding",
        stale_remedy=STALE_REMEDY,
    )
    logger.info("done: %s", out.summary())

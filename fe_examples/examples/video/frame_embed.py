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
from datetime import timedelta

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.clip import build_clip_udf, clip_initialization

logger = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    table_name: str = "video_clips",
    input_column: str = "frame",
    output_column: str = "frame_embedding",
    model_name: str = "",
    pretrained: str = "",
    dim: int = 0,
    register_timeout_min: int = 45,
    refresh_timeout_min: int = 120,
    poll_s: float = 10.0,
) -> None:
    conn = connect(cfg)
    target = cfg.table(table_name)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_clip_udf(cfg, dim=dim),
        inputs={"image": input_column},
        # The checkpoint is a constant of this binding, not of the Function
        # version: one registered version serves every checkpoint.
        initialization=clip_initialization(
            model_name=model_name, pretrained=pretrained
        ),
        output=output_column,
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())

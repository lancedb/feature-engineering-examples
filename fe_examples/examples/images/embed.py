"""Step: OpenCLIP image embeddings + a nearest-neighbour demo."""

from __future__ import annotations

import logging
from datetime import timedelta

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.clip import (
    build_clip_udf,
    clip_initialization,
    encode_text_query,
)

logger = logging.getLogger(__name__)

# Columns shown for each search hit.
DEMO_COLUMNS = ("image_id", "label")


def similarity_demo(
    table,
    *,
    vector_column: str,
    query_text: str = "",
    model_name: str = "",
    pretrained: str = "",
) -> list[dict]:
    """Nearest images to ``query_text`` (client CLIP text tower) or to row 0's vector.

    The text query needs the ``[search]`` extra; without it we log a warning and
    fall back to row-to-row similarity so the step still finishes.
    """
    vec = None
    label = ""
    if query_text:
        try:
            vec = encode_text_query(
                query_text, model_name=model_name, pretrained=pretrained
            )
            label = f"query {query_text!r}"
        except ImportError as exc:
            logger.warning(
                "text query needs the [search] extra (%s); using row 0 instead", exc
            )
    if vec is None:
        seed = table.search().select([vector_column, *DEMO_COLUMNS]).limit(1).to_list()
        if not seed or seed[0].get(vector_column) is None:
            logger.warning("no seed row with a %s vector; skipping demo", vector_column)
            return []
        vec = seed[0][vector_column]
        label = f"row 0 (image_id={seed[0].get('image_id')!r})"
    hits = (
        table.search(vec, vector_column_name=vector_column)
        .select(list(DEMO_COLUMNS))
        .limit(5)
        .to_list()
    )
    logger.info("nearest to %s:\n%s", label, format_sample(hits))
    return hits


def run(
    cfg: Config,
    *,
    table_name: str = "images",
    input_column: str = "image",
    output_column: str = "embedding",
    model_name: str = "",
    pretrained: str = "",
    dim: int = 0,
    register_timeout_min: int = 45,
    refresh_timeout_min: int = 120,
    poll_s: float = 10.0,
    search_demo: bool = True,
    query_text: str = "",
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
    if search_demo:
        table = conn.open_table(out.table_name)
        table.checkout_latest()
        similarity_demo(
            table,
            vector_column=output_column,
            query_text=query_text,
            model_name=model_name,
            pretrained=pretrained,
        )

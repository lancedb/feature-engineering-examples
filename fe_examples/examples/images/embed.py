"""Step: OpenCLIP image embeddings + a nearest-neighbour demo."""

from __future__ import annotations

import logging

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.clip import (
    build_clip_udf,
    clip_initialization,
    encode_text_query,
)
from fe_examples.examples.fineweb.embed import seed_row
from fe_examples.examples.images.ingest import IMAGE_COLUMN, TABLE

logger = logging.getLogger(__name__)

OUTPUT_COLUMN = "embedding"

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
    """Nearest images to ``query_text`` (client CLIP text tower) or to a row's vector.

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
                "text query needs the [search] extra (%s); using a row's own vector "
                "instead",
                exc,
            )
    if vec is None:
        seed = seed_row(table, vector_column, [vector_column, *DEMO_COLUMNS])
        if seed is None:
            logger.warning("no row has a %s vector yet; skipping demo", vector_column)
            return []
        vec = seed[vector_column]
        label = f"image_id={seed.get('image_id')!r}'s own vector"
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
    model_name: str = "",
    pretrained: str = "",
    dim: int = 0,
    search_demo: bool = True,
    query_text: str = "",
) -> None:
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(TABLE),
        udf_def=build_clip_udf(cfg, dim=dim),
        inputs={"image": IMAGE_COLUMN},
        # The checkpoint is a constant of this binding, not of the Function
        # version: one registered version serves every checkpoint.
        initialization=clip_initialization(
            model_name=model_name, pretrained=pretrained
        ),
        output=OUTPUT_COLUMN,
    )
    logger.info("done: %s", out.summary())
    if search_demo:
        table = conn.open_table(out.table_name)
        table.checkout_latest()
        similarity_demo(
            table,
            vector_column=OUTPUT_COLUMN,
            query_text=query_text,
            model_name=model_name,
            pretrained=pretrained,
        )

"""Step: MiniLM embeddings on the fineweb sample + a nearest-neighbour demo."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.minilm import (
    build_minilm_udf,
    minilm_initialization,
)
from fe_examples.examples.fineweb.sample import TABLE, TEXT_COLUMN

logger = logging.getLogger(__name__)

OUTPUT_COLUMN = "embedding"


def seed_row(table: Any, vector_column: str, columns: list[str]) -> dict | None:
    """The first row whose ``vector_column`` is filled, or ``None``.

    Not simply row 0: a failed or partial refresh can leave it NULL while the
    rest are filled.
    """
    rows = (
        table.search()
        .where(f"{vector_column} IS NOT NULL")
        .select(columns)
        .limit(1)
        .to_list()
    )
    return rows[0] if rows else None


def similarity_demo(
    table,
    *,
    vector_column: str,
    text_column: str,
    query_text: str = "",
    model_id: str = "",
    extra_columns: tuple[str, ...] | list[str] = (),
    encode: Callable[[str], list[float]] | None = None,
) -> list[dict]:
    """Nearest neighbours of a query: ``query_text`` (client model) or a row's own vector.

    ``extra_columns`` are selected alongside ``text_column`` when the table has
    them (e.g. ``title`` for the products catalog). ``encode`` embeds
    ``query_text`` with the model that filled ``vector_column``; without it,
    the client-side MiniLM does, and without the ``[search]`` extra the demo
    falls back to the first row that has a vector, so the step still finishes.
    """
    extras = [c for c in extra_columns if c in table.schema.names and c != text_column]
    vec = None
    label = ""
    if query_text:
        if encode is None:
            from fe_examples.examples._shared.minilm import MODEL_ID, encode_query

            try:
                vec = encode_query(query_text, model_id=model_id or MODEL_ID)
            except ImportError as exc:
                logger.warning(
                    "text query needs the [search] extra (%s); using a row's own "
                    "vector instead",
                    exc,
                )
        else:
            vec = encode(query_text)
        label = f"query {query_text!r}"
    if vec is None:
        seed = seed_row(table, vector_column, [vector_column, text_column])
        if seed is None:
            logger.warning("no row has a %s vector yet; skipping demo", vector_column)
            return []
        vec = seed[vector_column]
        label = f"a row's own vector ({str(seed[text_column])[:60]!r})"
    hits = (
        table.search(vec, vector_column_name=vector_column)
        .select([*extras, text_column])
        .limit(5)
        .to_list()
    )
    for h in hits:
        h[text_column] = str(h[text_column])[:80]
    logger.info("nearest to %s:\n%s", label, format_sample(hits))
    return hits


def run(
    cfg: Config,
    *,
    model_id: str = "",
    dim: int = 0,
    search_demo: bool = True,
    query_text: str = "",
) -> None:
    conn = connect(cfg)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=cfg.table(TABLE),
        udf_def=build_minilm_udf(cfg, dim=dim),
        initialization=minilm_initialization(model_id=model_id),
        inputs={"text": TEXT_COLUMN},
        output=OUTPUT_COLUMN,
    )
    logger.info("done: %s", out.summary())
    if search_demo:
        table = conn.open_table(out.table_name)
        table.checkout_latest()
        similarity_demo(
            table,
            vector_column=OUTPUT_COLUMN,
            text_column=TEXT_COLUMN,
            query_text=query_text,
            model_id=model_id,
        )

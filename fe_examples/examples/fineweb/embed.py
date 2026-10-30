"""Step: MiniLM embeddings on the fineweb sample + a nearest-neighbour demo."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import timedelta

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples._shared.minilm import (
    build_minilm_udf,
    minilm_initialization,
)

logger = logging.getLogger(__name__)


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
    """Nearest neighbours of a query: ``query_text`` (client model) or row 0's own vector.

    ``extra_columns`` are selected alongside ``text_column`` when the table has
    them (e.g. ``title`` for the products catalog). ``encode`` embeds
    ``query_text`` with the model that filled ``vector_column``; without it,
    the client-side MiniLM does.
    """
    extras = [c for c in extra_columns if c in table.schema.names and c != text_column]
    if query_text:
        if encode is None:
            from fe_examples.examples._shared.minilm import MODEL_ID, encode_query

            vec = encode_query(query_text, model_id=model_id or MODEL_ID)
        else:
            vec = encode(query_text)
        label = f"query {query_text!r}"
    else:
        seed = table.search().select([vector_column, text_column]).limit(1).to_list()
        if not seed or seed[0].get(vector_column) is None:
            logger.warning("no seed row with a %s vector; skipping demo", vector_column)
            return []
        vec = seed[0][vector_column]
        label = f"row 0 ({str(seed[0][text_column])[:60]!r})"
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
    table_name: str = "fineweb_sample",
    input_column: str = "text",
    output_column: str = "embedding",
    model_id: str = "",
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
        udf_def=build_minilm_udf(cfg, dim=dim),
        initialization=minilm_initialization(model_id=model_id),
        inputs={"text": input_column},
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
            text_column=input_column,
            query_text=query_text,
            model_id=model_id,
        )

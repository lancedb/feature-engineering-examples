"""Step: OpenAI embeddings of product descriptions, then a similarity demo.

Copies at most ``--rows`` products into ``openai_products`` on the first run
and fills an ``openai_embedding`` column. The demo searches by a row's own
vector by default. ``--query-text`` embeds a query on the client instead,
which needs the ``[openai]`` extra and ``OPENAI_API_KEY`` in this shell.
"""

from __future__ import annotations

import logging

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.examples.fineweb.embed import similarity_demo
from fe_examples.examples.openai_api.common import (
    PRODUCT_COLUMNS,
    PRODUCTS_SOURCE,
    PRODUCTS_TABLE,
    PRODUCTS_TEXT,
    STALE_REMEDY,
    ensure_snapshot,
    estimate_cost,
    openai_secrets,
)
from fe_examples.examples.openai_api.embedding import (
    MAX_CHARS,
    MODEL,
    build_openai_embedding_udf,
    embedding_initialization,
    encode_query,
)

logger = logging.getLogger(__name__)

OUTPUT_COLUMN = "openai_embedding"

DEMO_EXTRA_COLUMNS = ("title", "category")


def run(
    cfg: Config,
    *,
    rows: int = 200,
    reset: bool = False,
    model: str = "",
    dim: int = 0,
    search_demo: bool = True,
    query_text: str = "",
) -> None:
    conn = connect(cfg)
    secrets = openai_secrets(conn, cfg)
    target = ensure_snapshot(
        conn,
        cfg,
        source_table=PRODUCTS_SOURCE,
        table_name=PRODUCTS_TABLE,
        columns=PRODUCT_COLUMNS,
        input_column=PRODUCTS_TEXT,
        rows=rows,
        reset=reset,
    )
    estimate_cost(
        conn.open_table(target),
        text_column=PRODUCTS_TEXT,
        output_column=OUTPUT_COLUMN,
        model=model or MODEL,
        max_chars=MAX_CHARS,
    )
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_openai_embedding_udf(cfg, dim=dim),
        initialization=embedding_initialization(model=model),
        inputs={"text": PRODUCTS_TEXT},
        output=OUTPUT_COLUMN,
        secrets=secrets,
        stale_remedy=STALE_REMEDY,
    )
    logger.info("done: %s", out.summary())
    if not search_demo:
        return
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    demo = dict(
        vector_column=OUTPUT_COLUMN,
        text_column=PRODUCTS_TEXT,
        extra_columns=DEMO_EXTRA_COLUMNS,
    )
    query = query_vector(query_text, model=model, dim=dim) if query_text else None
    similarity_demo(
        table,
        query_text=query_text if query is not None else "",
        encode=lambda _text: query,
        **demo,
    )


def query_vector(text: str, *, model: str, dim: int) -> list[float] | None:
    """``text`` embedded on this machine, or ``None`` when it cannot be.

    Only a missing ``[openai]`` extra or an OpenAI error (no key, refused) falls
    back to a row's own vector; anything else, including a failed search, propagates.
    """
    try:
        import openai
    except ImportError as exc:
        logger.warning(
            "--query-text needs the [openai] extra (%s); using a row's own vector instead",
            exc,
        )
        return None
    try:
        return encode_query(text, model=model, dim=dim)
    except openai.OpenAIError as exc:
        # The type only: OpenAI's message can echo a masked fragment of the key.
        logger.warning(
            "could not embed the query here (%s); using a row's own vector instead",
            type(exc).__name__,
        )
        return None

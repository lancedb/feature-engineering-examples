"""Client-side helpers the OpenAI steps share: the Secret check, the snapshot, the cost note.

Nothing here runs on a worker, and nothing imports ``openai``: the registry
imports these modules, and the base install has no OpenAI SDK.
"""

from __future__ import annotations

import logging
from typing import Any

from fe_examples.core.config import Config
from fe_examples.core.secrets import openai_secret, require_secret
from fe_examples.core.tables import snapshot_table, table_exists

logger = logging.getLogger(__name__)

SETUP_HINT = "store it with `OPENAI_API_KEY=sk-... uv run openai-setup`"

# A new Function version (a source change or a pin bump) or new binding settings
# cannot be rebound onto the copy's existing columns; copying again gives fresh
# ones. Two steps share each copy, so a reset clears the other one's columns too.
STALE_REMEDY = (
    "Run the step again with --reset: it copies the source again and binds anew. "
    "The copy is shared (openai-moderate with openai-rate, openai-embed with "
    "openai-classify), so the other step's columns go too: run it again after."
)

# USD per 1M input tokens, read from developers.openai.com on 2026-10-29. Output
# tokens are not counted: Embeddings and Decisions bill none, Moderations are free.
PRICE_PER_M_INPUT: dict[str, float] = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "gpt-6-luna": 0.10,
    "omni-moderation-latest": 0.0,
}

# Each feature step copies a source table into its own openai_* table (names
# before the config table_prefix) and sends one text column of it to OpenAI.
FINEWEB_SOURCE = "fineweb_sample"  # what fineweb-sample writes
FINEWEB_TABLE = "openai_fineweb"
FINEWEB_TEXT = "text"
PRODUCTS_SOURCE = "products"  # what ingest-products writes
PRODUCTS_TABLE = "openai_products"
PRODUCTS_TEXT = "description"

# The fineweb snapshot keeps FineWeb-Edu's own `score`, which openai-rate
# correlates with; the products snapshot keeps `category` for openai-classify.
FINEWEB_COLUMNS = ("id", "url", "text", "token_count", "score")
PRODUCT_COLUMNS = ("product_id", "title", "description", "category")


def openai_secrets(conn: Any, cfg: Config) -> list:
    """The Secret bindings for an OpenAI Function, after checking the Secret exists.

    Runs before registration, so a missing Secret says how to create it rather
    than failing inside the registration job.
    """
    binding = openai_secret(cfg)
    require_secret(conn, binding, hint=SETUP_HINT)
    return [binding]


def ensure_snapshot(
    conn: Any,
    cfg: Config,
    *,
    source_table: str,
    table_name: str,
    columns: tuple[str, ...],
    input_column: str,
    rows: int,
    reset: bool,
) -> str:
    """Copy at most ``rows`` rows of ``source_table`` into ``table_name`` on first run.

    The OpenAI steps bind to their own ``openai_*`` copy: the shared tables
    stay clean, ``--reset`` can drop the copy freely, and the copy caps how
    many rows a refresh can send, since a refresh itself cannot be capped.
    New source rows need ``--reset``. ``input_column`` is always copied, on
    top of ``columns``.
    """
    source, target = cfg.table(source_table), cfg.table(table_name)
    if table_exists(conn, target) and not reset:
        copy = conn.open_table(target)
        if input_column not in copy.schema.names:
            raise ValueError(
                f"{target} has no column {input_column!r}; copy it from {source} "
                "with --reset"
            )
        held = int(copy.count_rows())
        expected = rows
        if table_exists(conn, source):
            expected = min(rows, int(conn.open_table(source).count_rows()))
        if held != expected:
            logger.warning(
                "%s holds %d rows; --rows %d applies only when the copy is made "
                "(--reset copies %s again)",
                target,
                held,
                rows,
                source,
            )
        logger.info(
            "%s exists; refreshing the rows still NULL (--reset copies %s again)",
            target,
            source,
        )
        return target
    available = set(conn.open_table(source).schema.names)
    if input_column not in available:
        raise ValueError(f"{source} has no column {input_column!r} to send to OpenAI")
    keep = [c for c in dict.fromkeys((*columns, input_column)) if c in available]
    snapshot_table(conn, source, target, columns=keep, limit=rows, overwrite=True)
    logger.info("copied at most %d rows of %s into %s", rows, source, target)
    return target


def estimate_cost(
    table: Any,
    *,
    text_column: str,
    output_column: str,
    model: str,
    max_chars: int,
    tokens_per_row: int = 0,
) -> float:
    """Log, and return, the estimated cost of the rows the refresh will send.

    Counts the rows whose ``output_column`` is still NULL (all of them before
    the first binding) at about four characters per token, plus
    ``tokens_per_row`` for the question set. A rough figure, not a quote.
    """
    # An explicit limit: a remote query without one may stop at a default.
    query = table.search().select([text_column]).limit(max(int(table.count_rows()), 1))
    if output_column in table.schema.names:
        query = query.where(f"`{output_column}` IS NULL")
    pending = query.to_list()
    tokens = sum(
        min(len(str(r.get(text_column) or "")), max_chars) // 4 + tokens_per_row
        for r in pending
    )
    price = PRICE_PER_M_INPUT.get(model)
    if price is None:
        logger.info(
            "%d rows (~%d input tokens) go to %s; no price on file for it",
            len(pending),
            tokens,
            model,
        )
        return 0.0
    cost = tokens * price / 1_000_000
    logger.info(
        "%d rows (~%d input tokens) go to %s: about $%.4f at $%.2f per 1M input "
        "tokens. The rows leave the cluster.",
        len(pending),
        tokens,
        model,
        cost,
        price,
    )
    return cost


def read_rows(
    conn: Any, table_name: str, columns: list[str], limit: int = 10_000
) -> list[dict]:
    """Rows of ``table_name`` for a report, with only the ``columns`` that exist."""
    table = conn.open_table(table_name)
    table.checkout_latest()
    present = [c for c in columns if c in table.schema.names]
    return table.search().select(present).limit(limit).to_list()

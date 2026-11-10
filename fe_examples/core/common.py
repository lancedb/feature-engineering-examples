"""Shared CLI helpers: logging, the LanceDB connection, and display formatting."""

from __future__ import annotations

import logging
import os
import warnings
from typing import Any

from fe_examples.core.config import Config

logger = logging.getLogger(__name__)

# Third-party loggers that flood the console at INFO. Quieted to WARNING unless
# the user asks for --log-level DEBUG.
_NOISY_LOGGERS = (
    "lancedb",
    "lance",
    "httpx",
    "httpx2",  # huggingface_hub >= 1.0 logs every request through it
    "httpcore",
    "urllib3",
    "huggingface_hub",
    "datasets",
    "sentence_transformers",
    "transformers",
)


def setup_logging(level: str = "INFO") -> None:
    """Configure logging for a CLI/TUI run and quiet the noisy dependencies.

    Keeps ``fe_examples`` (our own logs) at ``level`` while dropping the verbose
    INFO chatter from lancedb/httpx and lance's Rust event logs (via
    ``LANCE_LOG``). Pass ``--log-level DEBUG`` to see everything again.
    """
    lvl = level.upper()
    if lvl != "DEBUG":
        os.environ.setdefault("LANCE_LOG", "warn")
    logging.basicConfig(
        level=lvl,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logging.getLogger("fe_examples").setLevel(lvl)
    if lvl != "DEBUG":
        for name in _NOISY_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)
        warnings.filterwarnings(
            "ignore", message="lancedb fork support is experimental"
        )


def format_sample(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    """Render a list of row dicts as a compact aligned table for logging.

    Long/opaque values are summarized (embeddings → ``[512 floats]``, bytes →
    ``<N B>``, structs → ``k=v``) so a feature preview reads cleanly instead of
    dumping raw Python.
    """
    if not rows:
        return "(no rows)"
    cols = columns or list(rows[0].keys())
    cells = [[format_cell(r.get(c)) for c in cols] for r in rows]
    widths = [
        min(40, max(len(c), *(len(row[i]) for row in cells)))
        for i, c in enumerate(cols)
    ]
    line = "  ".join(c.ljust(w) for c, w in zip(cols, widths, strict=False))
    sep = "  ".join("-" * w for w in widths)
    body = "\n".join(
        "  ".join(v[:w].ljust(w) for v, w in zip(row, widths, strict=False))
        for row in cells
    )
    return f"{line}\n{sep}\n{body}"


def format_cell(value: Any) -> str:
    """Compact, display-safe string for one table cell."""
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} B>"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        n = len(value)
        if n > 8 and all(isinstance(x, (int, float)) for x in value):
            return f"[{n} floats]"
        return f"[{n} items]" if n > 8 else repr(list(value))
    if isinstance(value, dict):
        return " ".join(f"{k}={v}" for k, v in value.items())
    text = str(value)
    first, _, rest = text.partition("\n")
    if rest:
        first = f"{first} …"
    if len(first) > 120:
        first = first[:119] + "…"
    return first


def ensure_database(config: Config) -> bool:
    """Create ``config``'s database when the cluster does not have it.

    Returns whether a create call was issued. ``create_database(exist_ok=True)``
    is idempotent, so this is one cheap round trip when the database is already
    there — and the alternative is a ``404 Database not found`` raised much
    later, from whichever step first touched a table.

    A failure here is logged and swallowed: the caller still gets a connection,
    and if the database really is missing the original 404 is a clearer error
    than anything this could raise in its place.
    """
    import lancedb

    try:
        catalog = lancedb.connect_catalog(
            config.host_override, api_key=config.lancedb_api_key
        )
        catalog.create_database(config.database_name, exist_ok=True)
    except Exception as exc:  # noqa: BLE001 - best effort; the 404 is clearer
        logger.debug(
            "could not ensure database %r exists: %s", config.database_name, exc
        )
        return False
    return True


# A create that lost the race, or a server that does not honour "exist_ok".
def _already_exists(exc: Exception) -> bool:
    """A create that found the name taken.

    ``AlreadyExistsError`` (lancedb 0.42), HTTP 409, or a message that says
    "already exists" (the SQL-job form). Not "conflict" or "409" anywhere in
    the text: a commit conflict is a real failure, and request IDs are hex.
    """
    from lancedb.remote.errors import AlreadyExistsError

    if isinstance(exc, AlreadyExistsError) or getattr(exc, "status_code", None) == 409:
        return True
    return "already exists" in str(exc).lower()


def ensure_namespace(conn: Any, config: Config) -> bool:
    """Ensure ``config``'s Function namespace exists. Returns whether it does.

    Unlike the database, a namespace is created *through the connection*, so
    this runs after connecting. Without it the first registration fails with
    ``404 Namespace not found: <name>`` — raised from inside a lazy listing,
    far from the call that caused it.

    ``mode="exist_ok"`` is passed but **not relied on**: this server answers
    409 Conflict for an existing namespace whatever the mode, unlike
    ``create_database(exist_ok=True)``, which is honoured. A conflict therefore
    means the postcondition already holds, which is success. Anything else is
    logged and swallowed, as in :func:`ensure_database`.
    """
    if not config.namespace_path:
        return True  # the root namespace always exists
    try:
        conn.create_namespace(config.namespace_path, mode="exist_ok")
    except Exception as exc:  # noqa: BLE001 - best effort; the 404 is clearer
        if _already_exists(exc):
            return True
        logger.debug(
            "could not ensure namespace %r exists: %s", config.namespace_path, exc
        )
        return False
    return True


def connect(config: Config):
    """Open the remote LanceDB connection described by ``config``."""
    import lancedb

    logger.info("connecting to %s via %s", config.db_uri, config.host_override)
    if config.create_database_if_missing:
        ensure_database(config)
    conn = lancedb.connect(
        config.db_uri,
        api_key=config.lancedb_api_key,
        region=config.lancedb_region,
        host_override=config.host_override,
    )
    if config.create_database_if_missing:
        ensure_namespace(conn, config)
    return conn

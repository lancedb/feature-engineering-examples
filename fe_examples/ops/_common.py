"""Shared plumbing for the ops CLIs: the connection controls and how they resolve.

``connect`` and ``load_config`` are imported here at module level on purpose:
tests point ``fe_examples.ops._common.connect`` / ``.load_config`` at fakes and
every ops command reaches the database through :func:`open_connection`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from fe_examples.core.common import connect, setup_logging
from fe_examples.core.config import Config, load_config


def open_connection(
    config: Path | None, db_uri: str | None, log_level: str
) -> tuple[Config, Any]:
    """Set up logging, resolve the config (with the ``--db-uri`` override), connect."""
    setup_logging(log_level)
    cfg = load_config(config, db_uri_override=db_uri)
    return cfg, connect(cfg)


# The three controls every ops command takes. Factories rather than shared
# OptionInfo instances so each command owns its own metadata.


def config_option() -> Any:
    return typer.Option(
        None, "--config", help="Path to config.yaml (default ./config.yaml)."
    )


def db_uri_option() -> Any:
    return typer.Option(None, "--db-uri", help="Override the config db_uri.")


def log_level_option(default: str = "WARNING") -> Any:
    return typer.Option(default, "--log-level", help="Logging level.")

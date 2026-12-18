"""Configuration loaded from ``config.yaml`` (or the environment).

The examples talk to one remote LanceDB Enterprise database. The YAML file is
the single source of truth for the credentials, the target database, and the
few knobs that apply to every step (table prefix, GPU marker, timeouts). See
``config-example.yaml`` for a documented template.

There is no local mode: the Function catalog (``create_function``,
``refresh_column_async`` on Enterprise) does not exist on an on-disk database.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

DEFAULT_DB_URI = "db://demos"
DEFAULT_REGION = "us-west-2"
DEFAULT_TABLE_PREFIX = "fe_examples_"
# How long every step waits for a Function registration (the first bake of a
# torch environment can take most of it) and, separately, for a column refresh.
DEFAULT_REGISTER_TIMEOUT_MIN = 45
DEFAULT_REFRESH_TIMEOUT_MIN = 240

VALID_CONFLICT_POLICIES = ("clone", "fail")

# Environment fallbacks, so a bug-bash shell can run without a config file.
ENV_API_KEY = "LANCEDB_API_KEY"
ENV_HOST_OVERRIDE = "LANCEDB_HOST_OVERRIDE"
ENV_REGION = "LANCEDB_REGION"
ENV_DB_URI = "LANCEDB_DB_URI"

_TRUTHY = {"true", "1", "yes", "on"}

# Keys an older config.yaml may still carry. They no longer do anything, so a
# value set on purpose is reported instead of being dropped without a word.
_RETIRED_KEYS = {
    "python_version": (
        "Functions run on the worker under the client's Python, which "
        "requires-python pins to 3.12"
    ),
    "hf_token": (
        "no Function received it; a token a Function needs is a Secret "
        "(AUTHORING.md section 8)"
    ),
}


def _as_bool(value: object, *, default: bool = False) -> bool:
    """Coerce a YAML scalar (native bool or a string like ``"false"``) to bool.

    YAML parses bare ``false`` to ``False`` but quoted ``"false"`` to the string
    ``"false"`` (truthy), so both forms are normalized. Absent/None → ``default``,
    which is ``False`` for an opt-in setting and ``True`` for an opt-out one.
    """
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return bool(value)


@dataclass
class Config:
    """Resolved configuration for one remote database."""

    lancedb_api_key: str
    host_override: str
    lancedb_region: str = DEFAULT_REGION
    db_uri: str = DEFAULT_DB_URI
    table_prefix: str = DEFAULT_TABLE_PREFIX
    gpu: bool = False
    register_timeout_min: int = DEFAULT_REGISTER_TIMEOUT_MIN
    refresh_timeout_min: int = DEFAULT_REFRESH_TIMEOUT_MIN
    # What to do when the server refuses a second Function column on a table
    # (server 1.17 accepts it): "clone" snapshots the table and binds there,
    # "fail" raises.
    on_binding_conflict: str = "clone"
    # Create the containers the examples write into when the cluster does not
    # have them: ``db_uri``'s database and the Function namespace derived from
    # ``table_prefix``. On by default so a fresh cluster works out of the box;
    # turn it off to make a typo in either an error rather than a new empty
    # database or namespace.
    create_database_if_missing: bool = True

    @property
    def register_timeout(self) -> timedelta:
        """How long a step waits for a Function registration (the env bake)."""
        return timedelta(minutes=self.register_timeout_min)

    @property
    def refresh_timeout(self) -> timedelta:
        """How long a step waits for a column refresh job."""
        return timedelta(minutes=self.refresh_timeout_min)

    @property
    def database_name(self) -> str:
        """The database part of ``db_uri`` (``db://demos`` -> ``demos``)."""
        return self.db_uri.split("://", 1)[-1].strip("/")

    def table(self, name: str) -> str:
        """The prefixed table name for an example table."""
        return f"{self.table_prefix}{name}"

    def function(self, name: str) -> str:
        """The catalog name for an example Function, e.g. ``image_info``.

        Bare: the server allows only alphanumerics and underscores in a Function
        name, so the example prefix cannot be joined into it. It is carried
        separately as :attr:`namespace_path`, which is what lancedb 0.41 takes
        on ``create_function``/``get_function``/``list_functions``/``drop_function``.

        (``lancedb.functions._FUNCTION_NAME`` still permits ``.`` and ``-``, so a
        dotted name passes client validation and is rejected by the server —
        worth a bug-bash entry.)
        """
        return name

    @property
    def namespace_path(self) -> list[str]:
        """The namespace example Functions are registered in, root when empty.

        Derived from ``table_prefix``: ``fe_examples_`` → ``["fe_examples"]``.
        """
        stem = self.table_prefix.rstrip("_")
        return [stem] if stem else []


# Uri schemes that mean "somewhere else, deliberately": passed through untouched.
_URI_PATH_PREFIXES = ("/", "./", "../", "~")


def normalize_db_uri(db_uri: str) -> str:
    """Restore the ``db://`` scheme on a scheme-less ``db_uri``.

    lancedb reads any uri that is *not* ``db://…`` as an on-disk database created
    relative to the working directory, so a bare ``demos`` would silently give you
    a local ``./demos/`` while you believe you are talking to the cluster. A bare
    name is always a mistake here, so it is corrected and logged at WARNING.
    """
    value = db_uri.strip()
    if not value or "://" in value or value.startswith(_URI_PATH_PREFIXES):
        return db_uri
    corrected = f"db://{value}"
    logger.warning(
        "db_uri %r has no scheme — using %r (lancedb would otherwise have opened "
        "an on-disk database at ./%s)",
        db_uri,
        corrected,
        value,
    )
    return corrected


def load_config(
    config_path: Path | None = None,
    *,
    db_uri_override: str | None = None,
    gpu_override: bool | None = None,
) -> Config:
    """Load configuration from ``config_path`` (default: ./config.yaml).

    The file is optional only when ``LANCEDB_API_KEY`` and
    ``LANCEDB_HOST_OVERRIDE`` are both set in the environment; otherwise a
    missing file, key, or host is an error naming what to add.

    ``db_uri_override`` (a ``--db-uri`` flag) and ``gpu_override`` (``--gpu``)
    take precedence over the file. They are resolved here rather than by
    assigning to the returned Config so :func:`normalize_db_uri` stays on the
    single path every caller uses.
    """
    if config_path is None:
        config_path = Path("config.yaml")

    data: dict = {}
    if config_path.exists():
        data = yaml.safe_load(config_path.read_text()) or {}

    api_key = data.get("lancedb_api_key") or os.environ.get(ENV_API_KEY)
    host = data.get("host_override") or os.environ.get(ENV_HOST_OVERRIDE)
    if not api_key or not host:
        missing = [
            name
            for name, value in (
                ("lancedb_api_key", api_key),
                ("host_override", host),
            )
            if not value
        ]
        where = (
            f"in {config_path}"
            if config_path.exists()
            else f"({config_path} not found — copy config-example.yaml to config.yaml)"
        )
        raise RuntimeError(
            f"missing required config {where}: {', '.join(missing)} "
            f"(or set {ENV_API_KEY} / {ENV_HOST_OVERRIDE})"
        )

    conflict = str(data.get("on_binding_conflict") or "clone").lower()
    if conflict not in VALID_CONFLICT_POLICIES:
        raise RuntimeError(
            f"invalid on_binding_conflict {conflict!r}; expected one of "
            f"{VALID_CONFLICT_POLICIES}"
        )

    for key, why in _RETIRED_KEYS.items():
        if data.get(key) is not None:
            logger.warning("config key %r in %s is ignored: %s", key, config_path, why)

    gpu = _as_bool(data.get("gpu")) if gpu_override is None else bool(gpu_override)
    return Config(
        lancedb_api_key=str(api_key),
        host_override=str(host),
        lancedb_region=str(
            data.get("lancedb_region") or os.environ.get(ENV_REGION) or DEFAULT_REGION
        ),
        db_uri=normalize_db_uri(
            db_uri_override
            or data.get("db_uri")
            or os.environ.get(ENV_DB_URI)
            or DEFAULT_DB_URI
        ),
        table_prefix=str(
            data.get("table_prefix")
            if data.get("table_prefix") is not None
            else DEFAULT_TABLE_PREFIX
        ),
        gpu=gpu,
        register_timeout_min=int(
            data.get("register_timeout_min") or DEFAULT_REGISTER_TIMEOUT_MIN
        ),
        refresh_timeout_min=int(
            data.get("refresh_timeout_min") or DEFAULT_REFRESH_TIMEOUT_MIN
        ),
        on_binding_conflict=conflict,
        create_database_if_missing=_as_bool(
            data.get("create_database_if_missing"), default=True
        ),
    )

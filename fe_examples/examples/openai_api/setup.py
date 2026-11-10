"""Step: store the OpenAI key as a Secret, then prove a worker can use it.

``OPENAI_API_KEY`` is read from this shell once and stored as the Secret
``openai_api_key`` in the example namespace, or rotated if it already exists.
The value is never logged, and no API returns it.

Then a one-row ``openai_probe`` table is refreshed by
:func:`~fe_examples.examples.openai_api.probe.openai_probe`, registered with the
Secret bound to ``OPENAI_API_KEY``. That tests the two hops the client cannot:
the Secret reaching the worker, and the worker reaching ``api.openai.com``.

Without ``OPENAI_API_KEY`` in the shell the stored Secret is used as it is, so
the probe can be re-run without the key at hand.
"""

from __future__ import annotations

import logging
import os
from datetime import timedelta
from typing import Any

import pyarrow as pa

from fe_examples.core.common import connect
from fe_examples.core.config import Config
from fe_examples.core.refresh import add_function_column
from fe_examples.core.secrets import (
    OPENAI_ENV_VAR,
    MissingSecretError,
    ensure_secret,
    openai_secret,
    secret_exists,
    secret_label,
)
from fe_examples.core.tables import write_table
from fe_examples.examples.openai_api.probe import (
    PROBE_FIELDS,
    PROBE_MODELS,
    build_openai_probe_udf,
)

logger = logging.getLogger(__name__)


class ProbeFailedError(RuntimeError):
    """The probe ran, but the key did not arrive or OpenAI did not answer it."""


def probe_batch(models: str) -> pa.RecordBatch:
    """The probe table's one row: which models to look for."""
    return pa.record_batch(
        {"id": [1], "models": [models]},
        schema=pa.schema([("id", pa.int64()), ("models", pa.string())]),
    )


def store_key(conn: Any, cfg: Config):
    """Store ``OPENAI_API_KEY`` from this shell, or confirm a stored one exists.

    Returns the ``EnvVarSecret`` binding to register Functions with.
    """
    binding = openai_secret(cfg)
    path = binding.secret_namespace_path
    label = secret_label(binding.secret_name, path)
    key = os.environ.get(OPENAI_ENV_VAR, "").strip()
    if key:
        outcome = ensure_secret(conn, binding.secret_name, key, namespace_path=path)
        logger.info(
            "%s Secret %s from %s (the value is not logged, and no API returns it)",
            outcome,
            label,
            OPENAI_ENV_VAR,
        )
        return binding
    if secret_exists(conn, binding.secret_name, namespace_path=path):
        logger.info("%s is not set; using the stored Secret %s", OPENAI_ENV_VAR, label)
        return binding
    raise MissingSecretError(
        f"Secret {label} does not exist and {OPENAI_ENV_VAR} is not set. "
        f"Run: {OPENAI_ENV_VAR}=sk-... uv run openai-setup"
    )


# Which steps need each probed model, for a key that can reach OpenAI but
# cannot use every model.
STEPS_BY_MODEL: dict[str, tuple[str, ...]] = {
    "gpt-6-luna": ("openai-classify", "openai-rate"),
    "text-embedding-3-small": ("openai-embed",),
    "omni-moderation-latest": ("openai-moderate",),
}


def report(row: dict) -> bool:
    """Log the probe's verdict. True when the key arrived and OpenAI answered it.

    A model the key cannot use is a warning naming the steps that need it, not
    a failure: the others still work.
    """
    reachable, status = row.get("reachable"), row.get("status")
    text = str(status)
    if reachable is True and text.startswith("ok"):
        logger.info("probe passed: %s", status)
        return True
    if reachable is True and text.startswith("key delivered") and "not listed:" in text:
        missing = [m.strip() for m in text.split("not listed:", 1)[1].split(",")]
        steps = sorted({s for m in missing for s in STEPS_BY_MODEL.get(m, ())})
        logger.warning(
            "probe passed, but this key cannot use %s; steps that need it: %s",
            ", ".join(missing),
            ", ".join(steps) or "none in this example",
        )
        return True
    logger.error("probe did not pass: reachable=%s status=%s", reachable, status)
    if reachable is False:
        logger.error(
            "the worker could not reach api.openai.com; outbound access from the "
            "Function sandbox is the open question (README: OpenAI, bug-bash notes)"
        )
    elif "not delivered" in str(status):
        logger.error(
            "OpenAI answered, but the Secret did not reach the worker; compare "
            "`uv run functions describe openai_probe` with the Secret name"
        )
    elif "HTTP 401" in str(status):
        logger.error(
            "OpenAI refused the stored key; rotate it with "
            "%s=sk-... uv run openai-setup",
            OPENAI_ENV_VAR,
        )
    return False


def run(
    cfg: Config,
    *,
    table_name: str = "openai_probe",
    models: str = PROBE_MODELS,
    register_timeout_min: int = 15,
    refresh_timeout_min: int = 15,
    poll_s: float = 5.0,
) -> None:
    """Store the key, re-create the probe table, and refresh the probe on it."""
    conn = connect(cfg)
    binding = store_key(conn, cfg)
    target = cfg.table(table_name)
    # Re-created every run, so the probe always computes a fresh row.
    write_table(conn, target, [probe_batch(models)], overwrite=True)
    out = add_function_column(
        conn=conn,
        cfg=cfg,
        table_name=target,
        udf_def=build_openai_probe_udf(cfg),
        inputs={"models": "models"},
        output={f: f for f in PROBE_FIELDS},
        secrets=[binding],
        register_timeout=timedelta(minutes=register_timeout_min),
        refresh_timeout=timedelta(minutes=refresh_timeout_min),
        poll_s=poll_s,
    )
    logger.info("done: %s", out.summary())
    table = conn.open_table(out.table_name)
    table.checkout_latest()
    rows = table.search().select(["models", *PROBE_FIELDS]).limit(1).to_list()
    row = rows[0] if rows else {}
    if not report(row):
        # Exit non-zero, so a script or the TUI does not go on to a paid step.
        raise ProbeFailedError(
            f"the OpenAI probe did not pass: {row.get('status')}. The Secret is "
            "stored; fix the cause above and run openai-setup again."
        )

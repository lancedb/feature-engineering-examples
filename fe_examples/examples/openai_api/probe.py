"""Function: the free ``models.list()`` call ``openai-setup`` runs on a worker.

It answers the two questions nothing on the client can, and keeps them apart:

* did the Secret binding put ``OPENAI_API_KEY`` into the worker's environment?
* can the worker reach ``api.openai.com`` at all?

Any HTTP response, a 401 included, proves the second, so the probe calls the
API even when no key arrived and reports both. It never raises: the probe
table is re-created on every run, so a neutral answer cannot go stale
(AUTHORING rule 4), and a raise would bury the answer inside a failed job.

The status never carries OpenAI's message text. Its 401 message echoes a
masked fragment of the key, and the status is stored in a plain column.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.package_specs import openai_pip
from fe_examples.core.types import input_schema, nullable_input, struct_out

# What the probe checks the key can list: the models the OpenAI steps use.
PROBE_MODELS = "text-embedding-3-small,omni-moderation-latest,gpt-6-luna"
PROBE_FIELDS = ("reachable", "status")
TIMEOUT_S = 20.0


def openai_probe(models: str) -> dict:
    """``{"reachable": bool, "status": str}`` for a comma-separated model list."""
    import os

    key = os.environ.get("OPENAI_API_KEY") or ""
    delivery = "key delivered" if key else "no OPENAI_API_KEY (Secret not delivered)"
    try:
        import openai
    except ImportError as exc:
        return {"reachable": False, "status": f"openai not installed: {exc}"}

    # A placeholder key still gets an HTTP answer, which is the egress test.
    client = openai.OpenAI(
        api_key=key or "not-delivered", max_retries=1, timeout=TIMEOUT_S
    )
    try:
        listed = {model.id for model in client.models.list()}
    except openai.APIConnectionError as exc:
        cause = exc.__cause__
        detail = f"{type(cause).__name__}: {cause}" if cause else type(exc).__name__
        return {
            "reachable": False,
            "status": f"{delivery}; api.openai.com unreachable ({detail[:200]})",
        }
    except openai.APIStatusError as exc:
        code = getattr(exc, "code", None) or "-"
        return {
            "reachable": True,
            "status": f"{delivery}; HTTP {exc.status_code} ({code})",
        }
    except Exception as exc:  # noqa: BLE001 - the probe reports; it never fails the job
        return {"reachable": False, "status": f"{delivery}; {type(exc).__name__}"}

    wanted = [m.strip() for m in (models or "").split(",") if m.strip()]
    missing = [m for m in wanted if m not in listed]
    if not key or missing:
        gap = f"; not listed: {', '.join(missing)}" if missing else ""
        return {
            "reachable": True,
            "status": f"{delivery}; {len(listed)} models listed{gap}",
        }
    return {"reachable": True, "status": f"ok: {delivery}; {len(listed)} models listed"}


def build_openai_probe_udf(cfg: Any):
    """Package :func:`openai_probe`. Never on a GPU: the work happens at OpenAI."""
    return function(
        name=cfg.function("openai_probe"),
        input_schema=input_schema(nullable_input("models", pa.string())),
        output_schema=struct_out(reachable=pa.bool_(), status=pa.string()),
        pip=openai_pip(),
        env=DEFAULT_WORKER_ENV,
        gpu=False,
    )(openai_probe)

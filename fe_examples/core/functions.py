"""Worker defaults and catalog reuse for native LanceDB Functions."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

from fe_examples.core.config import Config
from fe_examples.core.jobs import job_field
from fe_examples.core.secrets import secret_label

logger = logging.getLogger(__name__)

# Explicit caches until worker defaults are verified on Enterprise.
# https://linear.app/lancedb/issue/ENT-5523
WORKER_SCRATCH = "/run/lance/work"

# Visible in the catalog. Credentials belong in Secret bindings.
DEFAULT_WORKER_ENV: dict[str, str] = {
    "HF_HOME": f"{WORKER_SCRATCH}/hf_cache",
    "TORCH_HOME": f"{WORKER_SCRATCH}/torch_cache",
    # Suppress worker log noise until https://linear.app/lancedb/issue/ENT-5525
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def resolve_gpu(cfg: Config, gpu: bool | None = None) -> bool:
    """Use the model step's GPU selection unless the caller overrides it."""
    return cfg.gpu if gpu is None else gpu


def describe_udf(udf_def: Any) -> str:
    """One-paragraph description of a packaged Function for logs / dry runs."""
    rr = udf_def.registration_request
    inputs = ", ".join(
        f"{p.name}: {p.arrow_type}{'?' if p.nullable else ''}"
        for p in rr.signature.inputs
    )
    out = rr.signature.output
    if out.kind == "named_struct":
        output = (
            "struct{" + ", ".join(f"{f.name}: {f.arrow_type}" for f in out.fields) + "}"
        )
    else:
        output = str(out.arrow_type)
    env = rr.runtime.environment
    packages = ", ".join(env.packages) or "(none)"
    return (
        f"{rr.name}({inputs}) -> {output} | python {rr.runtime.python_version} | "
        f"{env.kind}: {packages} | gpu={'yes' if rr.runtime.gpu else 'no'} | "
        f"digest {rr.artifact.digest[:19]}…"
    )


# Catalog keys a server may use to echo back the source artifact digest. 0.41
# moved the environment into an OCI image, so the digest a client can compute
# (``registration_request.artifact.digest``) is no longer a field of its own.
_SOURCE_DIGEST_KEYS = ("artifact_digest", "source_digest", "digest")

# Registration inputs that ``FunctionVersion`` reports back and that change how
# a version runs without touching its source or runtime (lancedb 0.42.0b20).
_EXECUTION_CONTROLS = ("batch_size", "max_concurrency", "row_timeout_seconds")


def function_source_digest(fv: Any) -> str | None:
    """The packaged-source digest of a catalog version, or ``None``.

    lancedb 0.42 returns it as ``FunctionVersion.source_digest`` (ENT-3328).
    0.41 had nothing to compare: it replaced ``FunctionVersion.artifact`` with
    an OCI ``image`` whose manifest digest covers the built environment rather
    than the source. Some servers echo the digest back in ``metadata``.
    """
    source_digest = getattr(fv, "source_digest", None)
    if source_digest:
        return str(source_digest)
    artifact = getattr(fv, "artifact", None)
    digest = getattr(artifact, "digest", None)
    if digest:
        return str(digest)
    metadata = getattr(fv, "metadata", None) or {}
    if isinstance(metadata, Mapping):
        for key in _SOURCE_DIGEST_KEYS:
            if metadata.get(key):
                return str(metadata[key])
    return None


def find_registered(
    conn: Any,
    udf_def: Any,
    *,
    namespace_path: list[str] | None = None,
    secrets: Sequence[Any] | None = None,
) -> Any | None:
    """The catalog version registered from the same inputs as ``udf_def``.

    Reuse requires the same *packaged source*, the
    declared *runtime* (pip or conda packages, env, Python, GPU), the
    *signature*, *execution controls* and *Secret bindings*. Comparing the
    whole signature includes ``fixed_initialization``. Two checkpoints can
    share both source and vector width and still need different versions.

    Compare ``runtime_digest`` with ``registration_request.runtime.digest``
    (package order ignored). Older versions may lack a runtime digest. In
    that case let the server check for identical content at registration.
    Compare Secret bindings separately because they can change independently
    of the source and runtime.
    """
    rr = udf_def.registration_request
    bindings = tuple(udf_def.bind_secrets(secrets).secret_bindings) if secrets else ()
    # The catalog listing is lazy. Its HTTP request can fail during iteration.
    try:
        runtime_digest = rr.runtime.digest
        for fv in conn.list_functions(namespace_path=namespace_path or None):
            if getattr(fv, "name", None) != rr.name:
                continue
            if function_source_digest(fv) != rr.artifact.digest:
                continue
            if getattr(fv, "runtime_digest", None) != runtime_digest:
                continue  # None (an unverifiable environment) never matches
            if getattr(fv, "signature", None) != rr.signature:
                continue
            if any(
                getattr(fv, key, None) != getattr(rr, key, None)
                for key in _EXECUTION_CONTROLS
            ):
                continue
            if tuple(getattr(fv, "secret_bindings", None) or ()) != bindings:
                continue
            return fv
    except Exception as exc:  # noqa: BLE001 - listing is an optimization only
        logger.debug("list_functions failed (%s); registering without reuse", exc)
    return None


def ensure_function(
    conn: Any,
    udf_def: Any,
    *,
    timeout: timedelta,
    reuse: bool = True,
    namespace_path: list[str] | None = None,
    secrets: Sequence[Any] | None = None,
) -> Any:
    """Register ``udf_def`` (or reuse an identical catalog version) and return it.

    Versions are content-addressed, so re-registering an unchanged Function is
    harmless; ``reuse`` just skips the round trip (and the env-bake job) when
    the catalog already has the same artifact + runtime. The registration job
    can take many minutes the first time a torch environment is baked, hence
    the explicit ``timeout``.

    ``namespace_path`` is where the Function lives in the catalog. The server
    allows only alphanumerics and underscores in a *name*, so the example
    prefix cannot be joined into one; it is this instead.

    ``secrets`` are ``EnvVarSecret`` bindings (see ``fe_examples.core.secrets``):
    each names a Secret the database holds and the variable it arrives in.
    """
    rr = udf_def.registration_request
    if reuse:
        existing = find_registered(
            conn, udf_def, namespace_path=namespace_path, secrets=secrets
        )
        if existing is not None:
            logger.info(
                "function %s@%s already registered; reusing",
                existing.name,
                existing.version,
            )
            return existing
    logger.info("registering function: %s", describe_udf(udf_def))
    for binding in secrets or ():
        logger.info(
            "  secret: %s <- %s",
            binding.env_variable,
            secret_label(binding.secret_name, binding.secret_namespace_path),
        )
    job = conn.create_function_async(
        udf_def,
        secrets=list(secrets or ()) or None,
        namespace_path=namespace_path or None,
    )
    logger.info("create_function job %s", job_field(job, "id"))
    created = job.wait(timeout=timeout)
    created_namespace = list(getattr(created, "namespace_path", ()) or ())
    fn = conn.get_function(
        created.name,
        version=created.version,
        namespace_path=created_namespace or None,
    )
    logger.info("registered %s@%s", fn.name, fn.version)
    if rr.name != fn.name:
        logger.warning("catalog renamed %s -> %s", rr.name, fn.name)
    return fn

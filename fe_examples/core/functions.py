"""Package plain Python functions as Functions and register them once.

Feature Engineering V2 ships a Function as *source text*: ``lancedb.functions.udf``
reads the function's source, re-emits module-level imports, inlines referenced
module globals that are literals, and rejects everything else (closures,
classes, decorators, defaults, helpers defined in this package). Every example
Function is therefore a module-level ``def`` with its helpers nested inside, and
the only "parameters" it can take are module constants — which is what
:func:`package_udf`'s ``globals_override`` rebinds before packaging so the
value is inlined into the shipped source.
"""

from __future__ import annotations

import inspect
import logging
import sys
from collections.abc import Callable, Mapping
from datetime import timedelta
from typing import Any

import pyarrow as pa

from fe_examples.core.config import Config

logger = logging.getLogger(__name__)

# Worker-side environment every example Function gets. HF_HOME keeps model
# downloads out of the sandboxed cwd; the rest silences progress bars that would
# otherwise flood the worker logs. Stored in the catalog with the Function.
DEFAULT_WORKER_ENV: dict[str, str] = {
    "HF_HOME": "/tmp/hf_cache",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def _check_packageable(fn: Callable[..., Any]) -> None:
    """Fail early, with a pointed message, on the shapes ``udf`` cannot ship."""
    if not inspect.isfunction(fn):
        raise TypeError(
            f"{fn!r} is not a plain function; Functions cannot be classes, "
            "bound methods, or functools.partial objects"
        )
    if fn.__module__ == "__main__":
        raise TypeError(
            f"{fn.__name__} is defined in __main__; move it into an importable "
            "module so its source can be packaged"
        )
    if fn.__closure__:
        raise TypeError(
            f"{fn.__name__} captures closure variables; Functions must be "
            "module-level defs (use module constants + globals_override instead)"
        )
    for p in inspect.signature(fn).parameters.values():
        if p.default is not inspect.Parameter.empty:
            raise TypeError(
                f"{fn.__name__}: parameter {p.name!r} has a default; Function "
                "parameters cannot have defaults"
            )


def package_udf(
    fn: Callable[..., Any],
    *,
    cfg: Config,
    name: str,
    input_schema: pa.Schema | None = None,
    output_schema: pa.DataType | pa.Field | pa.Schema | None = None,
    pip: list[str] | tuple[str, ...] = (),
    conda: list[str] | tuple[str, ...] = (),
    conda_channels: list[str] | tuple[str, ...] = (),
    env: Mapping[str, str] | None = None,
    gpu: bool | None = None,
    needs_hf_token: bool = False,
    globals_override: Mapping[str, object] | None = None,
):
    """Apply ``lancedb.functions.udf`` to a module-level plain function.

    ``name`` is prefixed via ``cfg.function`` (``fe_examples.<name>``);
    ``python_version`` comes from the config so the worker bake matches;
    ``gpu`` defaults to ``cfg.gpu``. ``globals_override`` temporarily rebinds
    module-level constants referenced by the body (``MODEL_ID``, ``FAIL_EVERY``…)
    so the overridden literal is inlined into the shipped source, then restores
    them so local calls keep the defaults. Override values must be literals
    (``None``/bool/int/float/str/bytes/tuple) — the same rule the packager applies.
    """
    from lancedb.functions import udf

    _check_packageable(fn)
    module = sys.modules[fn.__module__]
    overrides = dict(globals_override or {})
    for key in overrides:
        if not hasattr(module, key):
            raise AttributeError(
                f"{fn.__module__} has no module constant {key!r} to override"
            )
    worker_env = dict(DEFAULT_WORKER_ENV)
    if needs_hf_token and cfg.hf_token:
        worker_env["HF_TOKEN"] = cfg.hf_token
    worker_env.update(env or {})

    saved = {key: getattr(module, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(module, key, value)
        return udf(
            fn,
            name=cfg.function(name),
            input_schema=input_schema,
            output_schema=output_schema,
            pip=tuple(pip),
            conda=tuple(conda),
            conda_channels=tuple(conda_channels),
            env=worker_env,
            python_version=cfg.python_version,
            gpu=cfg.gpu if gpu is None else bool(gpu),
        )
    finally:
        for key, value in saved.items():
            setattr(module, key, value)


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


def function_source_digest(fv: Any) -> str | None:
    """The packaged-source digest of a catalog version, or ``None``.

    0.41 replaced ``FunctionVersion.artifact`` with an OCI ``image`` whose
    manifest digest covers the built environment rather than the source, so on
    such a catalog there is nothing to compare and this returns ``None``. Some
    servers echo the source digest back in ``metadata``.
    """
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


def find_registered(conn: Any, udf_def: Any) -> Any | None:
    """The catalog version whose name + source digest + runtime match ``udf_def``.

    Reuse needs the digest of the *packaged source*, which is the only thing a
    client can recompute. lancedb 0.41 replaced ``FunctionVersion.artifact``
    with an OCI ``image`` whose manifest digest covers the built environment
    instead, so on such a catalog there is usually nothing to compare and this
    returns ``None``. That is deliberate: registering again is correct (the
    server is content-addressed and reuses the baked environment), whereas
    matching on name alone would silently reuse a stale body whenever a
    ``globals_override`` changed a constant without changing the signature.
    """
    rr = udf_def.registration_request
    try:
        versions = conn.list_functions()
    except Exception as exc:  # noqa: BLE001 - listing is an optimization only
        logger.debug("list_functions failed (%s); registering without reuse", exc)
        return None
    for fv in versions:
        if getattr(fv, "name", None) != rr.name:
            continue
        if function_source_digest(fv) != rr.artifact.digest:
            continue
        runtime = getattr(fv, "runtime", None)
        if runtime is not None and runtime != rr.runtime:
            continue
        return fv
    return None


def ensure_function(
    conn: Any,
    udf_def: Any,
    *,
    timeout: timedelta,
    reuse: bool = True,
) -> Any:
    """Register ``udf_def`` (or reuse an identical catalog version) and return it.

    Versions are content-addressed, so re-registering an unchanged Function is
    harmless; ``reuse`` just skips the round trip (and the env-bake job) when
    the catalog already has the same artifact + runtime. The registration job
    can take many minutes the first time a torch environment is baked, hence
    the explicit ``timeout``.
    """
    rr = udf_def.registration_request
    if reuse:
        existing = find_registered(conn, udf_def)
        if existing is not None:
            logger.info(
                "function %s@%s already registered; reusing",
                existing.name,
                existing.version,
            )
            return existing
    logger.info("registering function: %s", describe_udf(udf_def))
    job = conn.create_function_async(udf_def)
    logger.info("create_function job %s", getattr(job, "id", None))
    created = job.wait(timeout=timeout)
    fn = conn.get_function(created.name, version=created.version)
    logger.info("registered %s@%s", fn.name, fn.version)
    if rr.name != fn.name:
        logger.warning("catalog renamed %s -> %s", rr.name, fn.name)
    return fn

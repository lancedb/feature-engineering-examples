"""Package plain Python functions and classes as Functions and register them once.

Feature Engineering V2 ships a Function as *source text*. ``lancedb.function``
reads the function's or class's source, re-emits its imports, copies in the
module globals it references, and rejects what it cannot ship (closures,
lambdas, ``functools.partial``, bound methods, decorated wrappers, parameter
defaults on the callable, nested classes, unannotated ``__init__`` parameters)
with an error that names the fix. :func:`package_udf` adds only what this repo
needs on top: the worker environment, the GPU default, the catalog name, and
``globals_override``, which rebinds a module constant before packaging so the
new value is what the shipped source carries.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import timedelta
from typing import Any

import pyarrow as pa

from fe_examples.core.config import Config
from fe_examples.core.jobs import job_field
from fe_examples.core.secrets import secret_label

logger = logging.getLogger(__name__)

# The one writable path inside the Function sandbox. Everything else is bound
# read-only: the sandbox unshares the mount namespace, binds the image root, the
# standard devices, the work directory and the GPU devices, then makes the root
# read-only and chroots. A cache anywhere else fails at the first write — and
# reports it as a *download* failure three frames up, which is why this is a
# named constant with this comment attached (lancedb ENT-3331).
WORKER_SCRATCH = "/run/lance/work"

# Worker-side environment every example Function gets. The model caches must sit
# under WORKER_SCRATCH; the rest silences progress bars that would otherwise
# flood the worker logs. Stored in the catalog with the Function.
DEFAULT_WORKER_ENV: dict[str, str] = {
    "HF_HOME": f"{WORKER_SCRATCH}/hf_cache",
    "TORCH_HOME": f"{WORKER_SCRATCH}/torch_cache",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def package_udf(
    target: Callable[..., Any] | type,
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
    globals_override: Mapping[str, object] | None = None,
):
    """Apply ``lancedb.function`` to a module-level function or class.

    lancedb checks the shape itself, so this adds no checks of its own beyond
    ``globals_override`` naming a constant that exists. What it adds:

    - ``name`` goes through ``cfg.function`` (bare: the example prefix is the
      ``fe_examples`` namespace, ``cfg.namespace_path``).
    - ``env`` is layered over :data:`DEFAULT_WORKER_ENV`, which keeps the model
      caches in the sandbox's one writable path. It is stored with the Function
      and shown by ``functions describe``, so it is not for credentials: bind a
      Secret instead (``fe_examples.core.secrets``).
    - ``gpu`` defaults to ``cfg.gpu``.
    - ``globals_override`` temporarily rebinds module-level constants the body
      references (``DIM``, ``FAIL_EVERY``…), so lancedb copies the new value into
      the shipped source, then restores them so local calls keep the defaults.
      A value must be one lancedb can copy: ``None``, bool, int, str, bytes,
      finite float, a tuple/list/dict/set of those, a PyArrow type, field or
      schema, or a NumPy array. Each distinct value packages as its own
      content-addressed Function version.

    The worker's Python is lancedb's default, the version of the interpreter
    that builds the Function. ``requires-python`` pins that to 3.12, so the
    bodies run remotely under the version the offline tests run them under.

    A **class** is the stateful form: ``__init__`` runs once per remote
    instance, ``__call__`` runs per row or per batch, and an optional
    ``close()`` runs when the instance retires. Its annotated ``__init__``
    parameters become *initialization fields*: constants of each binding,
    passed alongside the column references.
    """
    from lancedb.functions import function as lancedb_function

    # Looked up leniently: a target lancedb rejects (a builtin, a partial) may
    # have no module, and lancedb's error is the one worth seeing.
    module_name = getattr(target, "__module__", None) or ""
    module = sys.modules.get(module_name)
    overrides = dict(globals_override or {})
    for key in overrides:
        if not hasattr(module, key):
            raise AttributeError(
                f"{module_name or target!r} has no module constant {key!r} to override"
            )
    worker_env = {**DEFAULT_WORKER_ENV, **(env or {})}

    saved = {key: getattr(module, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(module, key, value)
        return lancedb_function(
            target,
            name=cfg.function(name),
            input_schema=input_schema,
            output_schema=output_schema,
            pip=tuple(pip),
            conda=tuple(conda),
            conda_channels=tuple(conda_channels),
            env=worker_env,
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

    lancedb 0.42.0b20 documents the rule on ``FunctionVersion``: equal source
    digests alone do not make a version reusable. The *packaged source*, the
    declared *runtime* (pip or conda packages, env, Python, GPU), the
    *signature*, the *execution controls* and the *Secret bindings* must all
    match, because each one changes what runs. Matching on the source alone
    would keep running an old environment after a pin bump.

    The runtime is compared by ``runtime_digest`` against
    ``registration_request.runtime.digest`` (package order ignored). A version
    without one is never reused — "a missing digest cannot establish a match" —
    and that is every version registered before the server exposed runtime
    identity (all of them on the demos cluster as of 2026-11-20). Skipping
    reuse costs one registration, which is correct: the server is
    content-addressed and returns the existing version for identical content.

    The Secret bindings are not part of the source either, so the same body
    registered without its Secret has the same digest — and reusing that
    version would fail on its first row, with no key.
    """
    rr = udf_def.registration_request
    bindings = tuple(udf_def.bind_secrets(secrets).secret_bindings) if secrets else ()
    # The whole scan is guarded, not just the call: 0.41 returns a lazy
    # ``Listing`` whose HTTP request happens on iteration, so a missing
    # namespace or an unreachable catalog raises from the loop. (In 0.39 this
    # returned a plain list and guarding the call was enough.)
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

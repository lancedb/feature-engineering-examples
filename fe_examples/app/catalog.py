"""The Functions page's catalog views, kept free of Streamlit so tests can call them.

The catalog describes a registered version — identity, OCI image, signature,
Secrets, runtime settings — but not its source: it keeps only the packaged
source's digest. The source shown under a version is what *this repo* ships
for that Function. The app compares the digest of a local definition or a
builder's default output with the digest of the registered version.
"""

from __future__ import annotations

import base64
import importlib
import inspect
import json
import logging
import pkgutil
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lancedb import FunctionDefinition

from fe_examples.app.model import short_timestamp
from fe_examples.ops.functions import (
    function_created,
    function_image,
    function_namespace,
    function_state,
)

logger = logging.getLogger(__name__)

_BUILDER = re.compile(r"build_\w+_udf")
_REPO = Path(__file__).resolve().parents[2]


def _get(obj: Any, *path: str) -> Any:
    """``getattr`` (or dict lookup) along ``path``; ``None`` at the first miss."""
    for key in path:
        if obj is None:
            return None
        obj = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    return obj


# --- metadata ----------------------------------------------------------------

# Runtime settings a version may carry; unset ones are left out of the table.
_SETTINGS = (
    ("batch_size", "Batch size"),
    ("max_concurrency", "Max concurrency"),
    ("row_timeout_seconds", "Row timeout (s)"),
    ("result_stability", "Result stability"),
    ("gpu_class", "GPU class"),
)


def function_metadata(fv: Any) -> list[dict[str, str]]:
    """``Field``/``Value`` rows for a catalog version, in reading order."""
    rows: list[tuple[str, Any]] = [
        ("Name", _get(fv, "name")),
        ("Version", _get(fv, "version")),
        ("Namespace", function_namespace(fv)),
        ("State", function_state(fv)),
        ("Created (UTC)", short_timestamp(function_created(fv))),
        ("Object id", _get(fv, "object_id")),
        ("Location", _get(fv, "location")),
        ("Source digest", _get(fv, "source_digest")),
        ("Runtime digest", _get(fv, "runtime_digest")),
    ]
    image = function_image(fv)
    if image != "-":
        built = " (built from source)" if _get(fv, "image", "source") else ""
        rows.append(("Image", image + built))
    descriptor = _get(fv, "image", "descriptor") or {}
    python = _get(descriptor, "python")
    if python:
        rows.append(
            (
                "Python",
                " ".join(
                    str(p)
                    for p in (
                        _get(python, "version"),
                        _get(python, "implementation"),
                        _get(python, "abi_tag") and f"({_get(python, 'abi_tag')})",
                    )
                    if p
                ),
            )
        )
    rows.append(("Entrypoint", _get(descriptor, "entrypoint")))
    interface = _get(descriptor, "interface")
    if interface:
        rows.append(
            ("Interface", f"{_get(interface, 'type')} v{_get(interface, 'version')}")
        )
    requires = _get(descriptor, "requires")
    if requires is not None:
        rows.append(("Requires", _requirements(requires)))
    behavior = _get(descriptor, "behavior") or {}
    if behavior:
        rows.append(
            (
                "Behavior",
                ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in behavior.items()),
            )
        )
    models = _get(fv, "image", "models") or ()
    if models:
        rows.append(("Models", ", ".join(_model_label(m) for m in models)))
    for attr, label in _SETTINGS:
        rows.append((label, _get(fv, attr)))
    for binding in _get(fv, "secret_bindings") or ():
        secret = "/".join(
            [
                *(_get(binding, "secret_ref", "namespace_path") or ()),
                str(_get(binding, "secret_ref", "name") or "?"),
            ]
        )
        rows.append(
            (
                "Secret",
                f"{_get(binding, 'variable') or '?'} ← {secret} "
                f"({_get(binding, 'kind') or '?'})",
            )
        )
    for key, value in sorted((_get(fv, "metadata") or {}).items()):
        rows.append((f"metadata.{key}", value))
    return [
        {"Field": label, "Value": str(value)}
        for label, value in rows
        if value not in (None, "", "-")
    ]


def _requirements(requires: Any) -> str:
    """``GPU (lance.cuda × 1), kernel ≥ 5.15.0`` or ``CPU``."""
    parts = []
    for cap in _get(requires, "capabilities") or ():
        kind = str(_get(cap, "type") or "?")
        count = _get(cap, "device_count")
        label = "GPU" if "cuda" in kind or "gpu" in kind else kind
        parts.append(f"{label} ({kind}{f' × {count}' if count else ''})")
    if not parts:
        parts.append("CPU")
    kernel = _get(requires, "kernel_min")
    if kernel:
        parts.append(f"kernel ≥ {kernel}")
    return ", ".join(parts)


def _model_label(model: Any) -> str:
    return str(_get(model, "name") or _get(model, "id") or model)


def function_signature(fv: Any) -> list[dict[str, str]]:
    """Show the type of each field and any values fixed on the version."""
    rows = []
    for param in _get(fv, "signature", "inputs") or ():
        access = _get(param, "blob_access")
        rows.append(_sig_row("input", param, f" (blob: {access})" if access else ""))
    output = _get(fv, "signature", "output")
    if output is not None:
        fields = _get(output, "fields") or ()
        if fields:
            for field in fields:
                rows.append(_sig_row("output", field))
        else:
            rows.append(_sig_row("output", output, name="(value)"))
    # Initialization fields are constants of each binding, not columns.
    for field in _get(fv, "signature", "initialization") or ():
        rows.append(_sig_row("init", field))
    fixed = _get(fv, "signature", "fixed_initialization") or ()
    if fixed:
        for row in rows:
            row["Value"] = ""
    for item in fixed:
        row = _sig_row("fixed", _get(item, "field"))
        row["Value"] = str(_get(item, "value"))
        rows.append(row)
    return rows


def _sig_row(
    role: str, node: Any, suffix: str = "", *, name: str = ""
) -> dict[str, str]:
    nullable = _get(node, "nullable")
    arrow = str(_get(node, "arrow_type") or _get(node, "kind") or "?")
    return {
        "Role": role,
        "Name": name or str(_get(node, "name") or "?"),
        "Arrow type": arrow + suffix,
        "Nullable": "" if nullable is None else ("yes" if nullable else "no"),
    }


# --- this repo's source -------------------------------------------------------


@dataclass(frozen=True)
class LocalFunction:
    """A Function as this repo packages it with default settings."""

    name: str
    symbol: str  # ``module:attr``
    path: str  # repo-relative file defining the symbol
    source: str  # the shipped source: what the worker runs
    digest: str
    packages: tuple[str, ...]


FunctionSource = FunctionDefinition | Callable[..., FunctionDefinition]


def function_sources(
    package: str = "fe_examples.examples",
) -> dict[str, FunctionSource]:
    """Local @function definitions and configurable builders, skipping re-exports."""
    root = importlib.import_module(package)
    found: dict[str, FunctionSource] = {}
    for info in pkgutil.walk_packages(root.__path__, f"{package}."):
        try:
            module = importlib.import_module(info.name)
        except Exception:
            logger.debug("skipping %s", info.name, exc_info=True)
            continue
        for attr, value in vars(module).items():
            is_builder = _BUILDER.fullmatch(attr) and inspect.isfunction(value)
            if not (isinstance(value, FunctionDefinition) or is_builder):
                continue
            if value.__module__ == module.__name__:
                found[f"{module.__name__}:{attr}"] = value
    return found


def shipped_source(udf_def: Any) -> str:
    """The source text a packaged Function ships (decoded from its artifact)."""
    artifact = udf_def.registration_request.artifact
    content = artifact.content
    data = _get(content, "data") or ""
    if _get(content, "encoding") == "base64":
        data = base64.b64decode(data).decode()
    if artifact.kind == "python_bundle":
        files = json.loads(data)["files"]
        return "\n\n".join(f"# {name}\n{code.rstrip()}" for name, code in files.items())
    return str(data)


def local_functions(cfg: Any) -> dict[str, LocalFunction]:
    """This repo's Functions by catalog name, packaged with ``cfg`` and defaults."""
    out: dict[str, LocalFunction] = {}
    for name, symbol in function_sources().items():
        try:
            udf_def = symbol if isinstance(symbol, FunctionDefinition) else symbol(cfg)
            rr = udf_def.registration_request
            source = shipped_source(udf_def)
        except Exception:
            logger.debug("could not package %s", name, exc_info=True)
            continue
        path = Path(inspect.getsourcefile(inspect.unwrap(symbol)) or "")
        out.setdefault(
            rr.name,
            LocalFunction(
                name=rr.name,
                symbol=name,
                path=str(path.relative_to(_REPO))
                if path.is_relative_to(_REPO)
                else str(path),
                source=source,
                digest=rr.artifact.digest,
                packages=tuple(_get(rr.runtime, "environment", "packages") or ()),
            ),
        )
    return out

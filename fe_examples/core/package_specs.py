"""Pinned pip requirements for remote Function environments.

A registered Function's ``pip=[...]`` list is baked into a content-addressed
environment on the cluster (uv lock + hash-pinned install). Two Functions with
identical package lists share one bake, so every list here is built from the
same small set of pins.

The client no longer installs torch/transformers (the demos use row-to-row
similarity), so pins are constants rather than read from the local venv. An
environment variable ``{PACKAGE}_PACKAGE_SPEC`` (e.g. ``TORCH_PACKAGE_SPEC``)
overrides a pin verbatim so a different build can be targeted without code
changes. Set overrides before importing decorated Functions, which read their
pins at module import. The worker runtime injects ``pyarrow`` itself; never list lancedb,
pylance, or pyarrow here.
"""

from __future__ import annotations

import os
import re

# Linux / CPython 3.12 wheels available on PyPI at the time of writing. Re-check
# these when bumping requires-python: the worker runs the client's Python.
_DEFAULT_PINS: dict[str, str] = {
    "torch": "torch==2.14.1",
    "transformers": "transformers==5.20.2",
    "open-clip-torch": "open-clip-torch==3.3.0",
    "sentence-transformers": "sentence-transformers==6.2.0",
    "pillow": "pillow==13.0.0",
    "numpy": "numpy==2.5.4",
    "pypdf": "pypdf==6.21.2",
    "langchain-text-splitters": "langchain-text-splitters==1.1.3",
    "av": "av==19.0.2",
    # Includes `client.decisions`, which the Decisions Functions call.
    "openai": "openai==3.46.0",
    # cl100k_base token counts for the bulk embedding Function. The encoding
    # file is downloaded on first use (cached under TIKTOKEN_CACHE_DIR).
    "tiktoken": "tiktoken==0.14.0",
}


def _env_var(package: str) -> str:
    """``{PACKAGE}_PACKAGE_SPEC`` with non-alphanumerics normalized to ``_``."""
    return re.sub(r"[^0-9A-Za-z]+", "_", package).upper() + "_PACKAGE_SPEC"


def package_spec(package: str) -> str:
    """The pinned requirement for ``package``, or its env override verbatim."""
    override = os.environ.get(_env_var(package))
    if override:
        return override
    try:
        return _DEFAULT_PINS[package]
    except KeyError as exc:
        raise KeyError(
            f"no default pin for {package!r}; add it to _DEFAULT_PINS or set {_env_var(package)}"
        ) from exc


def pip_list(*packages: str) -> list[str]:
    """Pinned requirements for ``packages`` (each via :func:`package_spec`)."""
    return [package_spec(p) for p in packages]


def imageinfo_pip() -> list[str]:
    return pip_list("pillow")


def clip_pip() -> list[str]:
    return pip_list("torch", "open-clip-torch", "pillow", "numpy")


def blip_pip() -> list[str]:
    return pip_list("torch", "transformers", "pillow")


def minilm_pip() -> list[str]:
    return pip_list("torch", "sentence-transformers", "numpy")


def pdf_pip() -> list[str]:
    return pip_list("pypdf", "langchain-text-splitters")


def tts_pip() -> list[str]:
    return pip_list("torch", "transformers", "numpy")


def whisper_pip() -> list[str]:
    return pip_list("torch", "transformers", "numpy")


def video_pip() -> list[str]:
    """The video chunker: PyAV decodes and re-encodes, pillow writes the frame PNG."""
    return pip_list("av", "pillow")


def openai_pip() -> list[str]:
    """OpenAI Functions: the SDK alone, no torch, so the bake takes seconds."""
    return pip_list("openai")


def openai_bulk_pip() -> list[str]:
    """The bulk embedding Function: the SDK plus tiktoken for exact token counts."""
    return pip_list("openai", "tiktoken")

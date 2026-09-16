"""A Function proving the conda environment backend resolves ``ffmpeg`` on the worker.

The body shells out to the real ``ffmpeg`` binary (not a bundled library), so
a row that comes back with a version line is direct evidence that the conda
env (``conda=["ffmpeg"]`` from ``conda-forge``) built and activated on the
cluster. A missing binary is reported in the value, never raised, so the
refresh job completes either way and the table tells the story.
"""

from __future__ import annotations

from typing import Any

from fe_examples.core.functions import package_udf


def ffmpeg_version(id: int) -> str:
    """First line of ``ffmpeg -version``, or a description of why it failed."""
    import subprocess

    try:
        out = subprocess.run(
            ["ffmpeg", "-version"],  # PATH lookup is the point of this probe
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"ffmpeg unavailable: {type(exc).__name__}: {exc}"
    if out.returncode != 0:
        detail = (out.stderr or out.stdout or "").strip().splitlines()
        return (
            f"ffmpeg exited {out.returncode}: {detail[0] if detail else '(no output)'}"
        )
    lines = out.stdout.splitlines()
    return lines[0] if lines else "ffmpeg produced no output"


def build_ffmpeg_udf(cfg: Any):
    """Package :func:`ffmpeg_version` with a conda environment (no pip at all)."""
    return package_udf(
        ffmpeg_version,
        cfg=cfg,
        name="ffmpeg_version",
        conda=["ffmpeg"],
        conda_channels=["conda-forge"],
    )

"""A Function proving the conda environment backend resolves ``ffmpeg`` on the worker.

The body shells out to the real ``ffmpeg`` binary (not a bundled library), so
a row that comes back with a version line is direct evidence that the conda
env (``conda=["ffmpeg"]`` from ``conda-forge``) built and activated on the
cluster. A missing binary is reported in the value, never raised, so the
refresh job completes either way and the table tells the story.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.types import input_schema, nullable_input


def ffmpeg_version(id: int) -> str:
    """First line of ``ffmpeg -version``, or a description of why it failed.

    ``id`` is bound only to give the Function a row to run on; its value is
    unused, including when it is NULL.
    """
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
    """Package :func:`ffmpeg_version` with a conda environment (no pip at all).

    The schemas are explicit for the same reason as ``faulty_score``: a bare
    ``id: int`` hint is a non-nullable parameter and every cluster column is
    nullable, so NULL rows would be skipped (an earlier server refused the
    binding outright).
    """
    return function(
        name=cfg.function("ffmpeg_version"),
        input_schema=input_schema(nullable_input("id", pa.int64())),
        output_schema=pa.field("ffmpeg_version", pa.string(), nullable=False),
        conda=["ffmpeg"],
        conda_channels=["conda-forge"],
        env=DEFAULT_WORKER_ENV,
        gpu=False,  # CPU work: never takes the config's GPU marker
    )(ffmpeg_version)

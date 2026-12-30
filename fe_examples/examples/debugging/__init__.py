"""Debugging demos: a Function that fails on purpose, and a conda-backed Function.

``demo-errors`` refreshes a deliberately faulty Function. Its default
interval exceeds the worker's failed-row limit. The step shows how to
inspect the failed job afterwards
(``job.failure()``, ``job.events()``, ``open_job``, NULL counts).
``demo-ffmpeg`` proves the conda environment backend by shelling out to
``ffmpeg`` on the worker.
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.debugging import seed_errors, seed_ffmpeg

_HELP = COMMON_HELP | {
    "rows": "Rows to seed (value == id, from 1).",
    "fail_every": "Values divisible by this raise ValueError (0 disables → the job succeeds).",
}

DEMO_ERRORS = Step(
    key="demo-errors",
    title="Generate a failed refresh job",
    description=(
        "Seed a small `(id, value)` table and refresh a `score` column with a "
        "Function that raises on every value divisible by N. With the defaults, "
        "5 of 40 rows fail, above the 5% limit. The step then prints the "
        "failed job's id, `job.failure()`, the `job.events()` tail, an `open_job` round trip "
        "and the NULL count. `--fail-every 0` shows the success path."
    ),
    run=seed_errors.run,
    tables=(seed_errors.TABLE,),
    params=params_from_signature(
        seed_errors.run,
        help=_HELP,
        bounds={"rows": (1, None), "fail_every": (0, None)},
    ),
)

DEMO_FFMPEG = Step(
    key="demo-ffmpeg",
    title="Probe ffmpeg via a conda env",
    description=(
        "Seed a tiny `(id,)` table and fill an `ffmpeg_version` column with a "
        'Function whose environment is `conda=["ffmpeg"]` from conda-forge (no '
        "pip). The value is the first line of `ffmpeg -version` on the worker, "
        "proving the conda backend resolved on the cluster."
    ),
    run=seed_ffmpeg.run,
    tables=(seed_ffmpeg.TABLE,),
    params=params_from_signature(
        seed_ffmpeg.run, help=_HELP, bounds={"rows": (1, None)}
    ),
)

EXAMPLE = Example(
    name="debugging",
    title="Debugging demos",
    description=(
        "Two small Functions for exploring the job surface: one that fails on "
        "purpose (inspect `job.failure()` and `job.events()` after the expected "
        "failed refresh) and one that proves the conda environment backend by "
        "running `ffmpeg -version` on the worker."
    ),
    modality="debugging",
    steps=(DEMO_ERRORS, DEMO_FFMPEG),
)

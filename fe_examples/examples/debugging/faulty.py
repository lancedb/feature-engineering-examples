"""A deliberately faulty Function for the error-debugging demo.

``value`` divisible by :data:`FAIL_EVERY` raises ``ValueError`` (playing the
role of corrupt input rows); every other row scores ``value / 10``.

Feature Engineering V2 has no skip-on-error policy in the SDK: a raising row
fails the whole refresh job (after the server's retries). That is the point of
this demo — the ``demo-errors`` step expects the failure and shows what a user
can inspect afterwards (``job.failure()``, ``job.events()``, ``open_job``).
:func:`build_faulty_udf` inlines a different :data:`FAIL_EVERY` via
``globals_override``; ``0`` disables the failure so the job succeeds.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.types import input_schema, nullable_input

FAIL_EVERY = 7


def faulty_score(value: int) -> float:
    """``value / 10``, or ``ValueError`` when ``value`` is a multiple of ``FAIL_EVERY``."""
    if value is None:
        return 0.0
    if FAIL_EVERY > 0 and value % FAIL_EVERY == 0:
        raise ValueError(f"synthetic failure for value {value}")
    return float(value) / 10


def build_faulty_udf(cfg: Any, *, fail_every: int | None = None):
    """Package :func:`faulty_score`; ``fail_every`` overrides the module default (``0`` disables).

    The schemas are explicit because the input must be **nullable**: a bare
    ``value: int`` hint declares a non-nullable parameter, and every column on
    the cluster is nullable. Earlier servers refused such a binding ("Function
    input 'value' type or nullability does not match registered parameter
    'value'"); server 1.17 accepts it but skips NULL rows, leaving them NULL.
    """
    overrides: dict[str, object] = {}
    if fail_every is not None:
        overrides["FAIL_EVERY"] = int(fail_every)
    return package_udf(
        faulty_score,
        cfg=cfg,
        name="faulty_score",
        input_schema=input_schema(nullable_input("value", pa.int64())),
        output_schema=pa.field("score", pa.float64(), nullable=False),
        gpu=False,  # CPU work: never takes the config's GPU marker
        globals_override=overrides,
    )

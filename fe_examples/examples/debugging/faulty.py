"""A deliberately faulty Function for the error-debugging demo.

The binding sets the failure interval. Use zero to score every row.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.types import input_schema, nullable_input

FAIL_EVERY = 7


class faulty_score:
    """Raise on multiples of the binding's failure interval."""

    def __init__(self, fail_every: int = FAIL_EVERY):
        self.fail_every = fail_every

    def __call__(self, value: int) -> float:
        if value is None:
            return 0.0
        if self.fail_every > 0 and value % self.fail_every == 0:
            raise ValueError(f"synthetic failure for value {value}")
        return float(value) / 10


def build_faulty_udf(cfg: Any):
    """Mark the input nullable so the worker scores NULL rows too."""
    return function(
        name=cfg.function("faulty_score"),
        input_schema=input_schema(nullable_input("value", pa.int64())),
        output_schema=pa.field("score", pa.float64(), nullable=False),
        env=DEFAULT_WORKER_ENV,
        gpu=False,  # CPU work: never takes the config's GPU marker
    )(faulty_score)

"""Function: OpenAI Decisions, classification and scoring returned as probabilities.

``POST /v1/decisions`` answers up to 400 typed questions about one input in one
request, and bills input tokens only. Every question becomes columns (see
:func:`fe_examples.core.types.decision_struct`), so a threshold can be chosen
at query time (``WHERE p_outdoor > 0.8``) instead of being baked into a label.

Two decorated subclasses share one implementation. Each fixes its own
question set and derives the output schema from the same JSON.

One request per row; the rows of a batch run on ``max_concurrency`` threads.
Error handling follows AUTHORING §3c: a refused question is NaN (0.0 would
claim "certainly not") and named in ``status``.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

import decisions_worker
from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.package_specs import openai_pip
from fe_examples.core.types import decision_struct, input_schema, nullable_input

# The product catalog: category to check against `category`, an ordinal score,
# and a predicate. "other" is the fallback the Decisions guide recommends.
PRODUCT_QUESTIONS_JSON = """[
  {"type": "choice", "name": "predicted_category",
   "instructions": "Which store department sells this product?",
   "choices": [{"value": "apparel"}, {"value": "kitchen"}, {"value": "electronics"},
               {"value": "garden"}, {"value": "books"}, {"value": "other"}]},
  {"type": "score", "name": "price_tier",
   "instructions": "How expensive does this product sound?",
   "levels": [{"label": "budget"}, {"label": "mid-range"}, {"label": "premium"}]},
  {"type": "predicate", "name": "outdoor",
   "instructions": "The product is meant for outdoor use."}
]"""

# FineWeb pages: an educational-value score on FineWeb-Edu's own 0-5 scale, so
# it can be rank-correlated with the dataset's classifier `score`.
FINEWEB_QUESTIONS_JSON = """[
  {"type": "score", "name": "edu_score",
   "instructions": "How useful would this web page be for teaching, from primary school to grade school?",
   "levels": [
     {"label": "0", "description": "No educational value."},
     {"label": "1", "description": "A little information on an educational topic, mixed with ads or unrelated material."},
     {"label": "2", "description": "Touches on educational topics but is not organised for learning."},
     {"label": "3", "description": "Suitable for teaching; introduces concepts found in a school curriculum."},
     {"label": "4", "description": "Clearly instructional, like a textbook section or tutorial."},
     {"label": "5", "description": "Outstanding teaching material, ready to use in a lesson."}]},
  {"type": "predicate", "name": "code",
   "instructions": "The page contains source code."},
  {"type": "predicate", "name": "advert",
   "instructions": "The page is mainly advertising or promotion."}
]"""


@function(
    init={"questions_json": PRODUCT_QUESTIONS_JSON},
    input_schema=input_schema(nullable_input("text", pa.string())),
    output_schema=decision_struct(PRODUCT_QUESTIONS_JSON),
    code=[decisions_worker],
    pip=openai_pip(),
    env=DEFAULT_WORKER_ENV,
    gpu=False,
)
class openai_product_signals(decisions_worker.OpenAIDecisions):
    """Category, price tier and an outdoor predicate for a product description."""


@function(
    init={"questions_json": FINEWEB_QUESTIONS_JSON},
    input_schema=input_schema(nullable_input("text", pa.string())),
    output_schema=decision_struct(FINEWEB_QUESTIONS_JSON),
    code=[decisions_worker],
    pip=openai_pip(),
    env=DEFAULT_WORKER_ENV,
    gpu=False,
)
class openai_fineweb_signals(decisions_worker.OpenAIDecisions):
    """Educational value on FineWeb-Edu's scale, plus code and advertising predicates."""


def decisions_initialization(
    *, model: str = "", max_concurrency: int = 0
) -> dict[str, Any]:
    """Initialization values for a binding; empty means the module defaults."""
    values: dict[str, Any] = {}
    if model:
        values["model"] = model
    if max_concurrency:
        values["max_concurrency"] = int(max_concurrency)
    return values

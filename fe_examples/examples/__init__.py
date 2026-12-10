"""Registry of self-contained example pipelines.

Each example lives in its own subpackage exporting an ``EXAMPLE`` spec. Both the
generated ``uv run <name>`` CLIs and the Streamlit app read this registry, so
adding an example here makes it available in both without further wiring.

Importing this module must stay cheap — the example modules declare their specs
without importing torch/transformers (those load lazily inside Function bodies).
"""

from __future__ import annotations

from fe_examples.core.spec import Example, Step
from fe_examples.examples.audio import EXAMPLE as AUDIO
from fe_examples.examples.debugging import EXAMPLE as DEBUGGING
from fe_examples.examples.fineweb import EXAMPLE as FINEWEB
from fe_examples.examples.images import EXAMPLE as IMAGES
from fe_examples.examples.openai_api import EXAMPLE as OPENAI
from fe_examples.examples.pdf import EXAMPLE as PDF
from fe_examples.examples.text import EXAMPLE as TEXT
from fe_examples.examples.video import EXAMPLE as VIDEO

EXAMPLES: tuple[Example, ...] = (
    FINEWEB,
    IMAGES,
    PDF,
    TEXT,
    AUDIO,
    DEBUGGING,
    OPENAI,
    VIDEO,
)


def all_examples() -> tuple[Example, ...]:
    return EXAMPLES


def get_example(name: str) -> Example:
    for ex in EXAMPLES:
        if ex.name == name:
            return ex
    raise KeyError(f"no example named {name!r}")


def iter_steps() -> list[tuple[Example, Step]]:
    """All (example, step) pairs, in registry order."""
    return [(ex, step) for ex in EXAMPLES for step in ex.steps]

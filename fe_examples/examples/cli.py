"""Generated click commands, one per registered step.

Console scripts in ``pyproject.toml`` point at module attributes named after the
step key with ``-`` → ``_`` (``fineweb-sample`` → ``fineweb_sample``). Every
command is built from the spec by :func:`fe_examples.core.spec.build_command`.
"""

from __future__ import annotations

from fe_examples.core.spec import build_command
from fe_examples.examples import iter_steps

__all__: list[str] = []

for _example, _step in iter_steps():
    _attr = _step.key.replace("-", "_")
    globals()[_attr] = build_command(_example, _step)
    __all__.append(_attr)

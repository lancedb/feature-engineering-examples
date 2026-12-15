"""Declarative spec for self-contained example pipelines.

An :class:`Example` is one end-to-end pipeline (e.g. the image feature workflow).
It owns an ordered list of :class:`Step`s (ingest, then feature stages), and each
step declares its tunable :class:`Param`s and a ``run(cfg, **params)`` callable.

This spec is the **single source of truth**: both the generated ``uv run <name>``
CLIs (:func:`build_command`) and the Streamlit app's forms render from it, so a step's
description and parameters are defined exactly once.

Keep this module import-cheap. The ``run`` callables and Function builders nest
their heavy imports (torch, transformers, …) inside their bodies, so importing
the registry to list/describe examples never pulls in the ML stack.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import click

from fe_examples.core.common import setup_logging
from fe_examples.core.config import Config, load_config


@dataclass(frozen=True)
class Param:
    """One tunable parameter: renders to a CLI option and an app form field."""

    name: str  # snake_case; maps to --kebab-case and the run() kwarg
    type: type  # str | int | float | bool
    default: Any
    help: str
    choices: tuple[str, ...] | None = None
    min: float | None = None
    max: float | None = None

    @property
    def cli_flag(self) -> str:
        return "--" + self.name.replace("_", "-")


@dataclass(frozen=True)
class Step:
    """One stage of a pipeline. ``run(cfg, **params)`` does the work."""

    key: str
    title: str
    description: str
    run: Callable[..., None]
    params: tuple[Param, ...] = ()
    # UI hint + CLI: the step registers a model Function. Such steps get a
    # --gpu/--no-gpu option that overrides the config's `gpu` marker.
    gpu: bool = False
    requires: str = ""  # UI hint, e.g. "run the ingest step first"
    # Tables the step reads or writes, before the config table_prefix, in the
    # order it touches them. Fixed per example: each step relies on the names
    # the previous one used, so they are not options. The app lists an
    # example's tables from these.
    tables: tuple[str, ...] = ()
    # UI: the step's name in a tab and in lists ("Embed"), short enough for
    # eight tabs in a row. ``title`` stays the heading. Blank = the title.
    label: str = ""
    # UI: which of ``tables`` the step creates as a view rather than a table,
    # so the app can say so instead of "no computed columns".
    views: tuple[str, ...] = ()

    @property
    def short(self) -> str:
        return self.label or self.title


# Help text for parameters that recur across steps. Per-step specs merge their
# own overrides on top (``COMMON_HELP | {...}``).
#
# A step's options are only what changes its result, plus paths to the user's
# own files. Table and column names are fixed per example (``Step.tables``),
# timeouts come from config.yaml (``register_timeout_min``,
# ``refresh_timeout_min``), and polling, write retries, batch sizes and source
# datasets are constants of the step.
COMMON_HELP: dict[str, str] = {
    "rows": "Number of rows.",
    "search_demo": "Run a vector-similarity demo after the refresh.",
    "query_text": "Text query for the search demo (needs the [search] extra).",
    "model_id": "Model id the Function loads on the worker.",
}

_TYPE_NAMES = {"str": str, "int": int, "float": float, "bool": bool}


def _annotation_type(annotation: Any) -> type:
    """Map a run() parameter annotation (possibly a string) to a scalar type."""
    if isinstance(annotation, type):
        return annotation
    text = str(annotation).replace("| None", "").replace("Optional", "").strip(" []")
    for token in text.replace("|", " ").split():
        if token in _TYPE_NAMES:
            return _TYPE_NAMES[token]
    return str


def params_from_signature(
    run: Callable[..., None],
    *,
    help: dict[str, str] | None = None,
    choices: dict[str, tuple[str, ...]] | None = None,
    bounds: dict[str, tuple[float | None, float | None]] | None = None,
) -> tuple[Param, ...]:
    """Derive ``Param``s from a ``run(cfg, *, ...)`` signature.

    Name/type/default come from the signature; ``help`` supplies descriptions
    (missing ones fall back to the humanized name). This keeps a step's params in
    lockstep with its ``run`` function without hand-restating every default.
    """
    help = help or {}
    choices = choices or {}
    bounds = bounds or {}
    out: list[Param] = []
    for name, p in inspect.signature(run).parameters.items():
        if name == "cfg" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        lo, hi = bounds.get(name, (None, None))
        out.append(
            Param(
                name=name,
                type=_annotation_type(p.annotation),
                default=p.default,
                help=help.get(name, name.replace("_", " ")),
                choices=choices.get(name),
                min=lo,
                max=hi,
            )
        )
    return tuple(out)


@dataclass(frozen=True)
class Example:
    """A self-contained example pipeline: a series of steps over one modality."""

    name: str
    title: str
    description: str
    modality: str  # text | image | pdf | audio | video | debugging
    steps: tuple[Step, ...] = field(default_factory=tuple)

    def step(self, key: str) -> Step:
        for s in self.steps:
            if s.key == key:
                return s
        raise KeyError(f"{self.name} has no step {key!r}")


# --- shared parameter resolution --------------------------------------------


def resolve_config(
    *,
    config: Path | None,
    db_uri: str | None,
    log_level: str,
    gpu: bool | None = None,
) -> Config:
    """Apply the common controls: set up logging, load config, apply overrides."""
    setup_logging(log_level)
    return load_config(config, db_uri_override=db_uri, gpu_override=gpu)


# --- CLI generation ---------------------------------------------------------


def _param_option(param: Param):
    """Build the ``click.option`` decorator for a :class:`Param`."""
    kwargs: dict[str, Any] = {
        "default": param.default,
        "show_default": True,
        "help": param.help,
    }
    if param.type is bool:
        flag = param.name.replace("_", "-")
        return click.option(f"--{flag}/--no-{flag}", param.name, **kwargs)
    if param.choices is not None:
        kwargs["type"] = click.Choice(param.choices)
    elif param.type is int:
        kwargs["type"] = (
            click.IntRange(param.min, param.max)
            if (param.min is not None or param.max is not None)
            else int
        )
    elif param.type is float:
        kwargs["type"] = (
            click.FloatRange(param.min, param.max)
            if (param.min is not None or param.max is not None)
            else float
        )
    else:
        kwargs["type"] = str
    return click.option(param.cli_flag, param.name, **kwargs)


def build_command(example: Example, step: Step) -> click.Command:
    """Generate a ``click.Command`` for one step (used as a console script)."""

    def _callback(config, db_uri, log_level, gpu=None, **params):
        cfg = resolve_config(config=config, db_uri=db_uri, log_level=log_level, gpu=gpu)
        step.run(cfg, **params)

    options = [
        click.Option(
            ["--config"],
            type=click.Path(dir_okay=False, path_type=Path),
            default=None,
            help="Path to config.yaml (default ./config.yaml).",
        ),
        click.Option(
            ["--db-uri", "db_uri"],
            default=None,
            help="Override the config db_uri.",
        ),
        click.Option(
            ["--log-level"],
            default="INFO",
            show_default=True,
            help="Logging level.",
        ),
    ]
    if step.gpu:
        options.append(
            click.Option(
                ["--gpu/--no-gpu", "gpu"],
                default=None,
                help="Register the model Function with the GPU marker (default: config `gpu`).",
            )
        )
    cmd = click.Command(
        name=step.key,
        callback=_callback,
        help=step.description.strip(),
        params=options,
    )
    # Layer the step's own params on top of the common options.
    for param in step.params:
        cmd = _param_option(param)(cmd)
    return cmd

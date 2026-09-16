"""Functions CLI: list, describe and drop registered Functions.

``uv run functions`` lists every ``FunctionVersion`` in the catalog::

    uv run functions
    uv run functions describe fe_examples.text_stats [--version fv_1234abcd]
    uv run functions drop fe_examples.text_stats --version fv_1234abcd [-y]
    uv run functions drop fe_examples.text_stats --all-versions [-y]

The two formatters at the top are pure (no Typer at call time) so the TUI's
Functions pane renders the same text.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import typer

from fe_examples.ops._common import (
    config_option,
    db_uri_option,
    log_level_option,
    open_connection,
)

logger = logging.getLogger(__name__)

app = typer.Typer(
    add_completion=False,
    help=__doc__,
    invoke_without_command=True,
    no_args_is_help=False,
)

_HEADER = (
    f"{'NAME':<36} {'VERSION':<14} {'RUNTIME':<8} {'PY':<5} {'GPU':<4} "
    f"{'PACKAGES':<28} CREATED"
)


# --- pure formatters (shared with the TUI) ----------------------------------


def _get(obj: Any, *path: str, default: Any = None) -> Any:
    """``getattr`` (or dict lookup) along ``path``; ``default`` at the first miss."""
    for key in path:
        if obj is None:
            return default
        obj = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    return default if obj is None else obj


def function_name(fv: Any) -> str:
    return str(_get(fv, "name", default="-"))


def function_version(fv: Any) -> str:
    return str(_get(fv, "version", default="-"))


def function_gpu(fv: Any) -> bool:
    return bool(_get(fv, "runtime", "gpu", default=False))


def function_packages(fv: Any) -> list[str]:
    packages = _get(fv, "runtime", "environment", "packages", default=()) or ()
    return [str(p) for p in packages]


def format_function_row(fv: Any) -> str:
    """One listing row: name, version, runtime kind, python, gpu, packages, created."""
    packages = function_packages(fv)
    shown = ", ".join(packages[:3]) + (
        f" +{len(packages) - 3}" if len(packages) > 3 else ""
    )
    return (
        f"{function_name(fv):<36} {function_version(fv):<14} "
        f"{_get(fv, 'runtime', 'kind', default='-')!s:<8} "
        f"{_get(fv, 'runtime', 'python_version', default='-')!s:<5} "
        f"{'gpu' if function_gpu(fv) else 'cpu':<4} "
        f"{shown or '-':<28} {_get(fv, 'created_at', default='-')}"
    )


def _describe_type(node: Any) -> str:
    """``arrow_type`` (and nullability) of a signature input/output/field."""
    arrow = _get(node, "arrow_type")
    kind = _get(node, "kind")
    text = str(arrow) if arrow else (str(kind) if kind else "?")
    if _get(node, "nullable") is True:
        text += " (nullable)"
    return text


def format_function_detail(fv: Any) -> str:
    """Render a ``FunctionVersion`` as text: identity, artifact, signature, runtime."""
    lines = [
        f"name:      {function_name(fv)}",
        f"version:   {function_version(fv)}",
        f"created:   {_get(fv, 'created_at', default='-')}",
    ]
    artifact = _get(fv, "artifact")
    if artifact is not None:
        lines.append(
            "artifact:  "
            f"{_get(artifact, 'kind', default='-')} "
            f"{_get(artifact, 'digest', default='')} "
            f"entrypoint={_get(artifact, 'entrypoint', default='-')}".rstrip()
        )
    inputs = _get(fv, "signature", "inputs", default=()) or ()
    lines.append("inputs:" if inputs else "inputs:    (none)")
    for param in inputs:
        lines.append(f"    {_get(param, 'name', default='?')}: {_describe_type(param)}")
    output = _get(fv, "signature", "output")
    if output is not None:
        lines.append(f"output:    {_describe_type(output)}")
        for field in _get(output, "fields", default=()) or ():
            lines.append(
                f"    {_get(field, 'name', default='?')}: {_describe_type(field)}"
            )
    runtime = _get(fv, "runtime")
    if runtime is not None:
        lines.append(
            "runtime:   "
            f"{_get(runtime, 'kind', default='-')} "
            f"python={_get(runtime, 'python_version', default='-')} "
            f"gpu={function_gpu(fv)}"
        )
        env_kind = _get(runtime, "environment", "kind")
        packages = function_packages(fv)
        channels = _get(runtime, "environment", "channels", default=()) or ()
        if env_kind or packages:
            lines.append(f"env:       {env_kind or '-'}")
            for pkg in packages:
                lines.append(f"    {pkg}")
            if channels:
                lines.append(f"    channels: {', '.join(map(str, channels))}")
        env_vars = _get(runtime, "env") or {}
        if env_vars:
            lines.append("env vars:")
            for key in sorted(env_vars):
                lines.append(f"    {key}={env_vars[key]}")
    for key in ("runtime_digest", "environment_digest"):
        digest = _get(fv, key)
        if digest:
            lines.append(f"{key}: {digest}")
    return "\n".join(lines)


def newest_first(versions: list[Any]) -> list[Any]:
    """Sort ``FunctionVersion``s by ``created_at`` (ISO text), newest first."""
    return sorted(
        versions, key=lambda fv: str(_get(fv, "created_at", default="")), reverse=True
    )


def _versions_named(conn: Any, name: str) -> list[Any]:
    return newest_first(
        [fv for fv in conn.list_functions() if function_name(fv) == name]
    )


# --- commands ---------------------------------------------------------------


@app.callback(invoke_without_command=True)
def list_functions(
    ctx: typer.Context,
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
) -> None:
    """List the Functions registered in the database's catalog."""
    if ctx.invoked_subcommand is not None:
        return
    cfg, conn = open_connection(config, db_uri, log_level)
    versions = sorted(
        conn.list_functions(),
        key=lambda fv: (function_name(fv), str(_get(fv, "created_at", default=""))),
    )
    typer.echo(f"db_uri: {cfg.db_uri}   functions: {len(versions)}")
    if not versions:
        typer.echo("  (no functions registered)")
        return
    typer.echo(_HEADER)
    typer.echo("-" * len(_HEADER))
    for fv in versions:
        typer.echo(format_function_row(fv))


@app.command()
def describe(
    name: str = typer.Argument(..., help="Function name, e.g. fe_examples.text_stats."),
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    version: str | None = typer.Option(
        None, "--version", help="Version to show (default: the newest)."
    ),
) -> None:
    """Show one Function version: signature, runtime, packages, digests."""
    cfg, conn = open_connection(config, db_uri, log_level)
    if version is not None:
        try:
            fv = conn.get_function(name, version=version)
        except Exception as exc:  # noqa: BLE001 - the SDK's error type is not fixed
            typer.secho(
                f"function {name}@{version} not found on {cfg.db_uri}: {exc}",
                fg="red",
                err=True,
            )
            raise typer.Exit(code=1) from None
    else:
        versions = _versions_named(conn, name)
        if not versions:
            typer.secho(f"no function named {name} on {cfg.db_uri}", fg="red", err=True)
            raise typer.Exit(code=1)
        fv = versions[0]
        if len(versions) > 1:
            typer.echo(f"({len(versions)} versions; showing the newest)")
    typer.echo(format_function_detail(fv))


@app.command()
def drop(
    name: str = typer.Argument(..., help="Function name to drop."),
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    version: str | None = typer.Option(None, "--version", help="Version to drop."),
    all_versions: bool = typer.Option(
        False, "--all-versions", help="Drop every version of the Function."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
) -> None:
    """Drop one version (``--version``) or every version (``--all-versions``)."""
    if (version is None) == (not all_versions):
        raise typer.BadParameter(
            "pass exactly one of --version or --all-versions", param_hint="--version"
        )
    cfg, conn = open_connection(config, db_uri, log_level)
    if all_versions:
        targets = [(name, function_version(fv)) for fv in _versions_named(conn, name)]
        if not targets:
            typer.secho(f"no function named {name} on {cfg.db_uri}", fg="red", err=True)
            raise typer.Exit(code=1)
    else:
        targets = [(name, str(version))]

    typer.echo(f"About to drop from {cfg.db_uri}:")
    for fn_name, fn_version in targets:
        typer.echo(f"  - {fn_name}@{fn_version}")
    if not yes:
        typer.confirm(
            "Proceed? Tables bound to these versions cannot refresh.", abort=True
        )

    failed = False
    for fn_name, fn_version in targets:
        try:
            ok = conn.drop_function(fn_name, version=fn_version)
        except Exception as exc:  # noqa: BLE001 - report and continue
            typer.secho(f"skip {fn_name}@{fn_version}: {exc}", fg="red")
            failed = True
            continue
        if ok:
            typer.secho(f"dropped {fn_name}@{fn_version}", fg="yellow")
        else:
            typer.secho(f"not found: {fn_name}@{fn_version}", fg="red")
            failed = True
    if failed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()

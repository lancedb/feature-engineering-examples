"""Functions CLI: list, describe and drop registered Functions.

``uv run functions`` lists every ``FunctionVersion`` in the catalog::

    uv run functions
    uv run functions describe fe_examples.text_stats [--version fv_1234abcd]
    uv run functions drop fe_examples.text_stats --version fv_1234abcd [-y]
    uv run functions drop fe_examples.text_stats --all-versions [-y]

The formatters at the top are pure (no Typer at call time), so the app's
Functions page reads the same fields the same way.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import UTC, datetime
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
    f"{'NAME':<36} {'VERSION':<10} {'NAMESPACE':<14} {'STATE':<8} {'IMAGE':<19} CREATED"
)


# --- pure formatters (shared with the app) ----------------------------------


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


def function_namespace(fv: Any) -> str:
    """Dotted namespace path, or ``-`` for the root namespace."""
    path = _get(fv, "namespace_path", default=()) or ()
    return ".".join(str(part) for part in path) or "-"


def function_image(fv: Any) -> str:
    """The OCI manifest digest (0.41+), falling back to the artifact digest."""
    digest = _get(fv, "image", "manifest_digest") or _get(fv, "artifact", "digest")
    return str(digest) if digest else "-"


def function_created(fv: Any) -> str:
    """Creation time as ISO text, from ``created_at_millis`` or ``created_at``."""
    millis = _get(fv, "created_at_millis")
    if millis is not None:
        moment = datetime.fromtimestamp(int(millis) / 1000, tz=UTC)
        return moment.isoformat(timespec="seconds")
    return str(_get(fv, "created_at", default="-"))


def function_state(fv: Any) -> str:
    return "disabled" if _get(fv, "disabled", default=False) else "active"


def format_function_row(fv: Any) -> str:
    """One listing row: name, version, namespace, state, image digest, created."""
    return (
        f"{function_name(fv):<36} {function_version(fv):<10} "
        f"{function_namespace(fv):<14} {function_state(fv):<8} "
        f"{function_image(fv)[:19]:<19} {function_created(fv)}"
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
    """Render a ``FunctionVersion`` as text: identity, image, signature, secrets.

    0.41 catalogs do not report the Python runtime: the environment is baked
    into the OCI image, and the manifest digest is what identifies it.
    """
    lines = [
        f"name:      {function_name(fv)}",
        f"version:   {function_version(fv)}",
        f"namespace: {function_namespace(fv)}",
        f"state:     {function_state(fv)}",
        f"created:   {function_created(fv)}",
    ]
    for key in ("object_id", "location"):
        value = _get(fv, key)
        if value:
            lines.append(f"{key + ':':<10} {value}")
    image = _get(fv, "image")
    if image is not None:
        source = " (source)" if _get(image, "source", default=False) else ""
        lines.append(
            f"image:     {_get(image, 'manifest_digest', default='-')}{source}"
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
    initialization = _get(fv, "signature", "initialization", default=()) or ()
    if initialization:
        lines.append("init:")
        for field in initialization:
            lines.append(
                f"    {_get(field, 'name', default='?')}: {_describe_type(field)}"
            )
    fixed = _get(fv, "signature", "fixed_initialization", default=()) or ()
    if fixed:
        lines.append("fixed init:")
        for item in fixed:
            field = _get(item, "field")
            lines.append(
                f"    {_get(field, 'name', default='?')}: {_describe_type(field)} "
                f"= {_get(item, 'value')!r}"
            )
    bindings = _get(fv, "secret_bindings", default=()) or ()
    if bindings:
        lines.append("secrets:")
        for binding in bindings:
            secret = _get(binding, "secret_ref", "name", default="?")
            lines.append(
                f"    {_get(binding, 'variable', default='?')} <- {secret} "
                f"({_get(binding, 'kind', default='?')})"
            )
    metadata = _get(fv, "metadata", default={}) or {}
    if metadata:
        lines.append("metadata:")
        for key in sorted(metadata):
            lines.append(f"    {key}={metadata[key]}")
    return "\n".join(lines)


def newest_first(versions: Iterable[Any]) -> list[Any]:
    """Sort ``FunctionVersion``s newest first, by creation time then version."""
    return sorted(
        versions,
        key=lambda fv: (function_created(fv), function_version(fv)),
        reverse=True,
    )


def namespace_option():
    return typer.Option(
        None,
        "--namespace",
        help="Catalog namespace (default: from table_prefix; '' for the root).",
    )


def resolve_namespace(cfg: Any, override: str | None) -> list[str]:
    """The namespace to act in: ``--namespace`` wins, else the config's.

    An explicit empty string means the root namespace, which is why this takes
    ``None`` rather than ``""`` as "not given".
    """
    if override is None:
        return list(cfg.namespace_path)
    return [part for part in override.split(".") if part]


def _versions_named(conn: Any, name: str, namespace: list[str]) -> list[Any]:
    # ``list_functions`` returns a paginated Listing on 0.41; it is iterable.
    return newest_first(
        [
            fv
            for fv in conn.list_functions(namespace_path=namespace or None)
            if function_name(fv) == name
        ]
    )


# --- commands ---------------------------------------------------------------


@app.callback(invoke_without_command=True)
def list_functions(
    ctx: typer.Context,
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    namespace: str | None = namespace_option(),
) -> None:
    """List the Functions registered in the database's catalog."""
    if ctx.invoked_subcommand is not None:
        return
    cfg, conn = open_connection(config, db_uri, log_level)
    ns = resolve_namespace(cfg, namespace)
    versions = sorted(
        conn.list_functions(namespace_path=ns or None),
        key=lambda fv: (function_name(fv), str(_get(fv, "created_at", default=""))),
    )
    typer.echo(
        f"db_uri: {cfg.db_uri}   namespace: {'.'.join(ns) or '(root)'}   "
        f"functions: {len(versions)}"
    )
    if not versions:
        typer.echo("  (no functions registered)")
        return
    typer.echo(_HEADER)
    typer.echo("-" * len(_HEADER))
    for fv in versions:
        typer.echo(format_function_row(fv))


@app.command()
def describe(
    name: str = typer.Argument(..., help="Function name, e.g. text_stats."),
    config: Path | None = config_option(),
    db_uri: str | None = db_uri_option(),
    log_level: str = log_level_option(),
    version: str | None = typer.Option(
        None, "--version", help="Version to show (default: the newest)."
    ),
    namespace: str | None = namespace_option(),
) -> None:
    """Show one Function version: signature, image, packages, digests."""
    cfg, conn = open_connection(config, db_uri, log_level)
    ns = resolve_namespace(cfg, namespace)
    if version is not None:
        try:
            fv = conn.get_function(name, version=version, namespace_path=ns or None)
        except Exception as exc:  # noqa: BLE001 - the SDK's error type is not fixed
            typer.secho(
                f"function {name}@{version} not found on {cfg.db_uri}: {exc}",
                fg="red",
                err=True,
            )
            raise typer.Exit(code=1) from None
    else:
        versions = _versions_named(conn, name, ns)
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
    namespace: str | None = namespace_option(),
) -> None:
    """Drop one version (``--version``) or every version (``--all-versions``)."""
    if (version is None) == (not all_versions):
        raise typer.BadParameter(
            "pass exactly one of --version or --all-versions", param_hint="--version"
        )
    cfg, conn = open_connection(config, db_uri, log_level)
    ns = resolve_namespace(cfg, namespace)
    if all_versions:
        targets = [
            (name, function_version(fv)) for fv in _versions_named(conn, name, ns)
        ]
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
            ok = conn.drop_function(
                fn_name, version=fn_version, namespace_path=ns or None
            )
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

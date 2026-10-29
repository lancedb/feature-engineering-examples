"""Spec → CLI generation."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from fe_examples.core.spec import (
    Example,
    Param,
    Step,
    build_command,
    params_from_signature,
)


def _run(
    cfg,
    *,
    table_name: str = "t",
    rows: int = 3,
    ratio: float = 0.5,
    flag: bool = True,
    variant: str | None = None,
):
    _run.calls.append(
        (
            cfg,
            dict(
                table_name=table_name,
                rows=rows,
                ratio=ratio,
                flag=flag,
                variant=variant,
            ),
        )
    )


_run.calls = []  # type: ignore[attr-defined]


def test_params_from_signature_types_and_help() -> None:
    params = params_from_signature(
        _run, help={"rows": "How many."}, bounds={"rows": (1, None)}
    )
    by_name = {p.name: p for p in params}
    assert by_name["table_name"].type is str
    assert by_name["rows"].type is int and by_name["rows"].min == 1
    assert by_name["ratio"].type is float
    assert by_name["flag"].type is bool
    assert by_name["variant"].type is str  # `str | None` collapses to str
    assert by_name["rows"].help == "How many."
    assert by_name["table_name"].help == "table name"
    assert Param("a_b", str, "", "").cli_flag == "--a-b"


def test_build_command_wires_common_options_and_params(
    config_yaml: Path, monkeypatch
) -> None:
    _run.calls.clear()
    step = Step(
        key="demo",
        title="Demo",
        description="Runs.",
        run=_run,
        params=params_from_signature(_run),
        gpu=True,
    )
    example = Example(
        name="ex", title="Ex", description="", modality="text", steps=(step,)
    )
    cmd = build_command(example, step)
    result = CliRunner().invoke(
        cmd,
        [
            "--config",
            str(config_yaml),
            "--db-uri",
            "elsewhere",
            "--gpu",
            "--rows",
            "7",
            "--no-flag",
            "--log-level",
            "WARNING",
        ],
    )
    assert result.exit_code == 0, result.output
    cfg, params = _run.calls[-1]
    assert cfg.db_uri == "db://elsewhere"
    assert cfg.gpu is True
    assert (
        params["rows"] == 7 and params["flag"] is False and params["table_name"] == "t"
    )
    assert "--gpu / --no-gpu" in CliRunner().invoke(cmd, ["--help"]).output
    assert "--mode" not in CliRunner().invoke(cmd, ["--help"]).output


def test_non_gpu_step_has_no_gpu_flag() -> None:
    step = Step(key="plain", title="P", description="", run=_run)
    cmd = build_command(
        Example(name="e", title="", description="", modality="text", steps=(step,)),
        step,
    )
    assert "--gpu" not in CliRunner().invoke(cmd, ["--help"]).output


def test_example_step_lookup() -> None:
    step = Step(key="a", title="", description="", run=_run)
    ex = Example(name="e", title="", description="", modality="text", steps=(step,))
    assert ex.step("a") is step
    try:
        ex.step("missing")
    except KeyError as exc:
        assert "missing" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected KeyError")

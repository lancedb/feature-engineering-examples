"""The run registry: real subprocesses, collected output, status, stop."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fe_examples.app import runner
from fe_examples.app.runner import (
    Run,
    RunRegistry,
    console_command,
    format_duration,
    step_command,
    tool_command,
)


def _wait(run: Run, timeout: float = 20.0) -> Run:
    deadline = time.monotonic() + timeout
    while not run.done and time.monotonic() < deadline:
        time.sleep(0.02)
    assert run.done, "run did not finish"
    return run


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_console_command_prefers_the_installed_script(tmp_path: Path):
    python = tmp_path / "python"
    (tmp_path / "stats").write_text("")
    assert console_command("stats", "m", "app", ["-x"], python=str(python)) == [
        str(tmp_path / "stats"),
        "-x",
    ]
    # No script next to the interpreter: invoke the command object directly.
    assert console_command("nope", "pkg.mod", "app", ["-x"], python=str(python)) == [
        str(python),
        "-c",
        "from pkg.mod import app as c; c()",
        "-x",
    ]


def test_step_and_tool_commands_target_the_right_objects(tmp_path: Path):
    python = str(tmp_path / "python")
    assert step_command("image-info", ["--a"], python=python)[2] == (
        "from fe_examples.examples.cli import image_info as c; c()"
    )
    assert tool_command("delete-table", [], python=python)[2] == (
        "from fe_examples.ops.delete_table import app as c; c()"
    )


def test_a_run_collects_output_and_finishes():
    reg = RunRegistry()
    run = reg.start(
        "demo", "step:x:demo", _py("print('one'); print('two')"), "uv run demo"
    )
    assert reg.latest("step:x:demo") is run
    _wait(run)
    assert run.status == "finished"
    assert run.returncode == 0
    assert run.lines == ["one", "two"]
    assert run.display == "uv run demo"
    assert run.duration() >= 0
    assert reg.active() == []
    assert reg.get(run.id) is run
    assert reg.get(999) is None


def test_a_failing_run_is_failed_and_newest_comes_first():
    reg = RunRegistry()
    first = _wait(reg.start("a", "k", _py("print('ok')")))
    second = _wait(reg.start("b", "k", _py("import sys; print('bad'); sys.exit(3)")))
    assert second.status == "failed"
    assert second.returncode == 3
    assert [r.id for r in reg.runs()] == [second.id, first.id]
    assert reg.latest("k") is second
    assert second.display == " ".join(second.command)


def test_launch_failure_is_reported_in_the_run():
    def boom(*_a, **_k):
        raise FileNotFoundError("no such script")

    reg = RunRegistry(popen=boom)
    run = reg.start("x", "k", ["missing"])
    assert run.done
    assert run.status == "failed"
    assert "failed to launch x" in run.lines[0]
    assert reg.stop(run) is False


def test_stop_terminates_a_running_subprocess():
    reg = RunRegistry()
    run = reg.start(
        "sleep", "k", _py("import time; print('up', flush=True); time.sleep(30)")
    )
    deadline = time.monotonic() + 10
    while not run.lines and time.monotonic() < deadline:
        time.sleep(0.02)
    assert run.status == "running"
    assert reg.active() == [run]
    assert reg.stop(run) is True
    _wait(run)
    assert run.status == "stopped"
    assert reg.stop(run) is False
    assert reg.clear_finished() == 1
    assert reg.runs() == []


def test_log_keeps_the_tail(monkeypatch):
    monkeypatch.setattr(runner, "MAX_LINES", 5)
    run = Run(id=1, label="x", key="k", command=[], display="")
    for i in range(8):
        run.append(f"line {i}")
    assert run.dropped == 3
    assert run.lines == [f"line {i}" for i in range(3, 8)]
    assert run.log().splitlines()[0] == "… 3 earlier lines not shown"
    assert run.log(tail=2).splitlines() == [
        "… 6 earlier lines not shown",
        "line 6",
        "line 7",
    ]
    fresh = Run(id=2, label="y", key="k", command=[], display="")
    assert fresh.log() == ""
    assert fresh.status == "running"


def test_format_duration():
    assert format_duration(42.9) == "42s"
    assert format_duration(185) == "3m 05s"
    assert format_duration(3720) == "1h 02m"

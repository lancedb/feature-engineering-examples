"""Run the generated CLIs in subprocesses and keep their output, server-wide.

Streamlit reruns a page script on every interaction and stops it when the user
navigates away, so a step cannot stream its output from inside a page the way
the TUI's worker thread does. Instead :class:`RunRegistry` owns the subprocess
and a reader thread per run; pages only *read* a :class:`Run` and poll it with
a fragment while it is still going. The registry is shared by every browser
session of one server (``st.cache_resource``), which for a local tool is what
you want: reload the page and your runs are still there.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Lines kept per run. A long refresh logs a heartbeat every poll; the head of a
# run is rarely what you are looking for, so the oldest lines go first.
MAX_LINES = 5000


def console_command(
    script: str,
    module: str,
    attr: str,
    argv: Sequence[str],
    *,
    python: str | None = None,
) -> list[str]:
    """The command line for one of the repo's console scripts.

    The installed script next to the interpreter when there is one (what
    ``uv run <script>`` executes), else the click/typer object invoked through
    ``python -c`` — the same fallback the TUI uses.
    """
    python = python or sys.executable
    exe = Path(python).with_name(script)
    if exe.exists():
        return [str(exe), *argv]
    return [python, "-c", f"from {module} import {attr} as c; c()", *argv]


def step_command(step_key: str, argv: Sequence[str], **kw: Any) -> list[str]:
    """A step's generated CLI (``fe_examples.examples.cli``)."""
    return console_command(
        step_key, "fe_examples.examples.cli", step_key.replace("-", "_"), argv, **kw
    )


def tool_command(name: str, argv: Sequence[str], **kw: Any) -> list[str]:
    """An ops CLI (``fe_examples.ops.<name>:app``)."""
    return console_command(
        name, f"fe_examples.ops.{name.replace('-', '_')}", "app", argv, **kw
    )


@dataclass
class Run:
    """One subprocess and everything it printed."""

    id: int
    label: str
    key: str  # what launched it: "step:<example>:<step>" or "tool:<name>"
    command: list[str]
    display: str  # the equivalent `uv run …` line
    started: float = field(default_factory=time.time)
    finished: float | None = None
    returncode: int | None = None
    stopped: bool = False
    dropped: int = 0  # lines discarded from the head (see MAX_LINES)
    lines: list[str] = field(default_factory=list)
    _proc: Any = field(default=None, repr=False)

    @property
    def status(self) -> str:
        """``running``, ``finished``, ``failed`` or ``stopped``."""
        if self.returncode is None:
            return "running"
        if self.stopped:
            return "stopped"
        return "finished" if self.returncode == 0 else "failed"

    @property
    def done(self) -> bool:
        return self.returncode is not None

    def duration(self, now: float | None = None) -> float:
        end = self.finished if self.finished is not None else (now or time.time())
        return max(0.0, end - self.started)

    def append(self, line: str) -> None:
        self.lines.append(line)
        overflow = len(self.lines) - MAX_LINES
        if overflow > 0:
            del self.lines[:overflow]
            self.dropped += overflow

    def log(self, tail: int | None = None) -> str:
        lines = list(self.lines)  # a snapshot: the reader thread keeps appending
        head = []
        hidden = self.dropped + (max(0, len(lines) - tail) if tail else 0)
        if tail:
            lines = lines[-tail:]
        if hidden:
            head = [f"… {hidden} earlier lines not shown"]
        return "\n".join(head + lines)


def format_duration(seconds: float) -> str:
    """``42s`` / ``3m 05s`` / ``1h 02m``."""
    secs = int(seconds)
    if secs < 60:
        return f"{secs}s"
    if secs < 3600:
        return f"{secs // 60}m {secs % 60:02d}s"
    return f"{secs // 3600}h {(secs % 3600) // 60:02d}m"


class RunRegistry:
    """Every run this server started, newest first."""

    def __init__(self, popen: Callable[..., Any] = subprocess.Popen) -> None:
        self._popen = popen
        self._runs: list[Run] = []
        self._lock = threading.Lock()
        self._next_id = 1

    def start(self, label: str, key: str, command: list[str], display: str = "") -> Run:
        """Launch ``command`` and return its :class:`Run` straight away."""
        with self._lock:
            run = Run(
                id=self._next_id,
                label=label,
                key=key,
                command=list(command),
                display=display or " ".join(command),
            )
            self._next_id += 1
            self._runs.insert(0, run)
        try:
            proc = self._popen(
                run.command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except Exception as exc:  # noqa: BLE001 - reported in the run's log
            run.append(f"✗ failed to launch {label}: {type(exc).__name__}: {exc}")
            run.returncode = -1
            run.finished = time.time()
            return run
        run._proc = proc
        threading.Thread(
            target=self._pump, args=(run, proc), name=f"run-{run.id}", daemon=True
        ).start()
        return run

    @staticmethod
    def _pump(run: Run, proc: Any) -> None:
        try:
            for line in proc.stdout or []:
                run.append(line.rstrip("\n"))
        finally:
            code = proc.wait()
            run.finished = time.time()
            run.returncode = code

    def stop(self, run: Run) -> bool:
        """Terminate a running subprocess; ``False`` if it had already ended.

        This stops the local CLI only. A server job it started — a refresh, an
        environment bake — keeps going; cancel that from the Jobs page.
        """
        if run.done or run._proc is None:
            return False
        run.stopped = True
        try:
            run._proc.terminate()
        except Exception:  # noqa: BLE001 - it ended between the check and here
            return False
        return True

    def runs(self) -> list[Run]:
        with self._lock:
            return list(self._runs)

    def get(self, run_id: int) -> Run | None:
        return next((r for r in self.runs() if r.id == run_id), None)

    def latest(self, key: str) -> Run | None:
        return next((r for r in self.runs() if r.key == key), None)

    def active(self) -> list[Run]:
        return [r for r in self.runs() if not r.done]

    def clear_finished(self) -> int:
        with self._lock:
            before = len(self._runs)
            self._runs = [r for r in self._runs if not r.done]
            return before - len(self._runs)

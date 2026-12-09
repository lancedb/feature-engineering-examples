"""Streamlit app: the browser counterpart of the Textual TUI.

``uv run app`` (the ``[app]`` extra) serves a multipage app built from the same
example registry as the CLIs and the TUI:

* **Overview** — the target database and every example, with which of its
  tables exist.
* **Examples** — one page per example: its pipeline status, one tab per step
  with a form generated from the step's ``Param`` spec, and a viewer for the
  example's tables. **Run** launches the step's generated CLI.
* **Browse** — Tables, Jobs, Functions and Runs, the TUI's read-only viewers
  (plus job cancel and Function drop, behind a confirmation).
* **Tools** — Stats, Cleanup and Delete table.

Steps and tools run as subprocesses of the server, exactly as in the TUI, so a
step behaves the same in the CLI, the TUI and here. Their output is collected
by a process-wide run registry (:mod:`fe_examples.app.runner`), so a run keeps
going — and stays visible — while you browse other pages.

The modules split the same way the TUI's do: :mod:`~fe_examples.app.model` and
:mod:`~fe_examples.app.runner` are pure and unit-tested without Streamlit;
:mod:`~fe_examples.app.data` is the cached database layer; ``views`` holds the
pages.
"""

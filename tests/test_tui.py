"""Pilot tests for the Textual TUI.

Drives the app headless via Textual's ``run_test`` harness (using ``asyncio.run``
so no pytest-asyncio plugin is required). The database boundary is the fake
connection from ``tests/_fakes.py``; ``load_config`` is stubbed so no
``config.yaml`` is needed on disk.
"""

from __future__ import annotations

import asyncio

import pyarrow as pa
from rich.text import Text
from textual.widgets import (
    Button,
    ContentSwitcher,
    DataTable,
    Input,
    Markdown,
    OptionList,
    Select,
    Static,
    Switch,
    Tree,
)

from fe_examples.core.jobs import format_job_label
from fe_examples.tui import app as tui_app
from fe_examples.tui.app import ConfirmAction, ConfirmDelete, ExamplesTUI
from tests._fakes import (
    FakeConn,
    FakeFailure,
    FakeJob,
    FakeJobInfo,
    FakeTable,
    fake_config,
    fake_function_version,
)

TABLES, JOBS, FUNCTIONS, TOOLS, EXAMPLES = range(5)


def _stub_config(monkeypatch) -> None:
    """Resolve a Config without a real config.yaml on disk."""
    monkeypatch.setattr(
        tui_app,
        "load_config",
        lambda path=None, *, db_uri_override=None, gpu_override=None: fake_config(
            db_uri=db_uri_override or "db://test"
        ),
    )


def _quiet_tables(monkeypatch) -> list:
    """No-op the startup/manual tables refresh; returns the call log.

    Also stubs ``load_config``: without a usable config the refresh reports the
    error into the nav instead of listing, so the call log would stay empty.
    """
    _stub_config(monkeypatch)
    calls: list = []
    monkeypatch.setattr(
        ExamplesTUI, "_list_tables", lambda self, cfg=None, epoch=0: calls.append(cfg)
    )
    return calls


def _quiet_jobs(monkeypatch) -> list:
    calls: list = []
    monkeypatch.setattr(
        ExamplesTUI, "_list_jobs", lambda self, cfg=None, epoch=0: calls.append(cfg)
    )
    return calls


def _quiet_functions(monkeypatch) -> list:
    calls: list = []
    monkeypatch.setattr(
        ExamplesTUI,
        "_list_functions",
        lambda self, cfg=None, epoch=0: calls.append(cfg),
    )
    return calls


def _text(widget) -> str:
    return str(widget.content)


def _section(app, index: int):
    return app.query_one("#nav", Tree).root.children[index]


def _labels(node) -> list[str]:
    return [n.label.plain for n in node.children]


async def _until(pilot, predicate, tries: int = 50) -> None:
    for _ in range(tries):
        await pilot.pause(0.05)
        if predicate():
            return
    await pilot.pause()


def _computed_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("image_id", pa.string()),
            pa.field(
                "embedding",
                pa.list_(pa.float32(), 2),
                metadata={
                    b"computed_column": b"true",
                    b"computed_column.kind": b"sql",
                    b"computed_column.expression": b"vec(image)",
                },
            ),
        ]
    )


# --- mounting / examples ----------------------------------------------------


def test_tui_mounts_all_sections(monkeypatch):
    refreshes = _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            tree = app.query_one("#nav", Tree)
            sections = [n.label.plain for n in tree.root.children]
            assert sections == ["Tables", "Jobs", "Functions", "Tools", "Examples"]
            # the app opens on the Tables view and refreshes the listing
            assert app.query_one("#main", ContentSwitcher).current == "table-pane"
            assert str(app.query_one("#run", Button).label) == "Refresh ⟳"
            assert len(refreshes) == 1
            # the where box is a plain SQL filter and is always available
            assert app.query_one("#table-filter", Input).display
            # jobs / functions are listed on demand
            assert _labels(_section(app, JOBS)) == ["↻ refresh"]
            assert _labels(_section(app, FUNCTIONS)) == ["↻ refresh"]
            assert _labels(_section(app, TOOLS)) == ["Stats", "Cleanup", "Delete Table"]
            assert len(_section(app, EXAMPLES).children) >= 1
            assert app.sub_title == "config.yaml"

            # first step auto-selected, description + form populated
            assert app._current is not None
            example, step = app._current
            assert example.name == "fineweb" and step.key == "fineweb-sample"
            assert app._fields
            assert app._gpu_select is None  # not a model step

            # selecting a model step rebuilds the form (regression: no dup ids)
            await app._select(example, example.step("fineweb-embed"))
            await pilot.pause()
            assert "search_demo" in app._fields
            assert "query_text" in app._fields
            assert isinstance(app.query_one("#param-gpu", Select), Select)

    asyncio.run(scenario())


def test_tui_renders_the_fineweb_example_steps(monkeypatch):
    """The registry reaches the nav, including the typed widgets per param kind."""
    _quiet_tables(monkeypatch)
    described: list[str] = []
    original_update = Markdown.update
    monkeypatch.setattr(
        Markdown,
        "update",
        lambda self, markdown: (
            described.append(markdown) if self.id == "desc" else None,
            original_update(self, markdown),
        )[1],
    )

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            fineweb = next(
                n
                for n in _section(app, EXAMPLES).children
                if n.data[1].name == "fineweb"
            )
            assert _labels(fineweb) == [
                "fineweb-sample",
                "fineweb-sql-features",
                "fineweb-text-stats",
                "fineweb-embed",
            ]
            example = fineweb.data[1]
            await app._select(example, example.step("fineweb-sample"))
            await pilot.pause()
            assert app._fields["rows"][1].value == "2000"
            assert isinstance(app._fields["overwrite"][1], Switch)

            await app._select(example, example.step("fineweb-embed"))
            await pilot.pause()
            for name in ("table_name", "model_id", "dim", "poll_s"):
                assert name in app._fields
            desc = described[-1]
            assert "MiniLM" in desc
            assert "Model Function" in desc  # gpu=True hint
            assert "run fineweb-sample first" in desc  # requires hint

            # selecting an example node shows its overview
            app.query_one("#nav", Tree).select_node(fineweb)
            await pilot.pause()
            assert described[-1].startswith("# fineweb-edu text features")
            assert app.query_one("#main", ContentSwitcher).current == "run-pane"

    asyncio.run(scenario())


# --- tables -----------------------------------------------------------------


def test_tui_table_viewer_populates_grid(monkeypatch):
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()

            app._set_table_names(["fe_examples_images"], ["fineweb_edu"], None)
            await pilot.pause()
            labels = _labels(_section(app, TABLES))
            assert labels == ["↻ refresh", "fe_examples_images", "fineweb_edu (shared)"]
            assert _section(app, TABLES).children[2].data == ("table", "fineweb_edu")

            app.query_one("#main").current = "table-pane"
            app._show_table(
                "fe_examples_images",
                ["image_id", "embedding"],
                [{"image_id": "a", "embedding": [0.1] * 512}],
                42,
                None,
                None,
                ["embedding"],
                3,
                5,
                "image_id: string\nƒ embedding: fixed_size_list<item: float>[512]  ← sql x",
            )
            await pilot.pause()
            info = _text(app.query_one("#table-info", Static))
            assert "fe_examples_images — 42 rows × 2 cols (showing 1)" in info
            assert "v3 (5 versions)" in info and "1 computed" in info
            grid = app.query_one("#table-view", DataTable)
            assert len(grid.columns) == 2
            assert len(grid.rows) == 1
            headers = [str(c.label) for c in grid.columns.values()]
            assert headers == ["image_id", "ƒ embedding"]
            # the schema fills the detail pane until a cell is picked
            detail = _text(app.query_one("#cell-value", Static))
            assert "ƒ embedding" in detail and "← sql x" in detail

            grid.focus()
            grid.move_cursor(row=0, column=1)
            await pilot.pause()
            detail = _text(app.query_one("#cell-value", Static))
            assert detail.startswith("embedding")
            assert "[512 floats]" not in detail
            assert "0.1, 0.1" in detail

            pane = app.query_one("#cell-detail")
            assert not pane.has_class("expanded")
            await pilot.press("d")
            assert pane.has_class("expanded")
            await pilot.press("d")
            assert not pane.has_class("expanded")

            # an error lands on the info line, as text
            app._show_table("fe_examples_images", [], [], 0, "RuntimeError: bad [x]")
            await pilot.pause()
            assert "bad [x]" in _text(app.query_one("#table-info", Static))

    asyncio.run(scenario())


def test_tui_where_filter_reaches_the_query(monkeypatch):
    """The where box drives both the count and the sample, and shows in the info."""
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)
    table = FakeTable(
        "fe_examples_images",
        [
            {"image_id": "a", "embedding": [1.0, 0.0]},
            {"image_id": "b", "embedding": None},
        ],
        schema=_computed_schema(),
        version=4,
    )
    conn = FakeConn({"fe_examples_images": table})
    monkeypatch.setattr(tui_app, "connect", lambda _cfg: conn)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app._where() is None
            app.query_one("#table-filter", Input).value = "  embedding IS NULL "
            assert app._where() == "embedding IS NULL"

            app.query_one("#main").current = "table-pane"
            app._open_table("fe_examples_images", "loading")
            await _until(
                pilot, lambda: "loading" not in _text(app.query_one("#table-info"))
            )

            assert table.wheres == ["embedding IS NULL"]
            assert table.counts == ["embedding IS NULL"]
            info = _text(app.query_one("#table-info", Static))
            assert "1 rows × 2 cols (showing 1)" in info
            assert "v4 (4 versions)" in info
            assert "1 computed" in info
            assert "where embedding IS NULL" in info
            grid = app.query_one("#table-view", DataTable)
            assert [str(c.label) for c in grid.columns.values()] == [
                "image_id",
                "ƒ embedding",
            ]
            assert "ƒ embedding" in _text(app.query_one("#cell-value", Static))

            # Enter in the box re-queries with the new predicate
            app.query_one("#table-filter", Input).value = ""
            app._on_filter_submitted(None)
            await _until(pilot, lambda: len(table.counts) == 2)
            assert table.counts[-1] is None
            assert "2 rows" in _text(app.query_one("#table-info", Static))

    asyncio.run(scenario())


def test_tui_run_refreshes_table_in_table_view(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        loaded: list[str] = []
        ran: list = []
        async with app.run_test() as pilot:
            await pilot.pause()
            app._load_table = lambda cfg, name, where=None, epoch=0: loaded.append(name)
            app._run_step = lambda step, argv: ran.append(step)
            app.query_one("#main").current = "table-pane"
            app._current_table = "fe_examples_pdfs"
            app.action_run()
            await pilot.pause()
        assert loaded == ["fe_examples_pdfs"]
        assert ran == []

    asyncio.run(scenario())


# --- running steps and tools --------------------------------------------------


def test_tui_run_builds_argv_and_dispatches(monkeypatch):
    """Pressing Run turns the form + global controls into the step CLI's argv."""
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        captured: dict = {}
        async with app.run_test() as pilot:
            await pilot.pause()
            example = app._current[0]
            app.query_one("#main", ContentSwitcher).current = "run-pane"
            app.query_one("#param-table-name", Input).value = "mytable"
            app.query_one("#db_uri", Input).value = "db://prod"
            app._run_step = lambda step, argv: captured.update(step=step, argv=argv)
            app.action_run()
            await pilot.pause()
            argv = captured["argv"]
            assert captured["step"].key == "fineweb-sample"
            assert "--mode" not in argv
            assert argv[argv.index("--db-uri") + 1] == "db://prod"
            assert argv[argv.index("--log-level") + 1] == "INFO"
            assert argv[argv.index("--table-name") + 1] == "mytable"
            assert "--overwrite" in argv
            assert "--gpu" not in argv and "--no-gpu" not in argv

            # a model step gets the gpu control: unset omits, gpu/no-gpu map to flags
            await app._select(example, example.step("fineweb-embed"))
            await pilot.pause()
            app.action_run()
            await pilot.pause()
            assert (
                "--gpu" not in captured["argv"] and "--no-gpu" not in captured["argv"]
            )
            app.query_one("#param-gpu", Select).value = "gpu"
            app.action_run()
            await pilot.pause()
            assert "--gpu" in captured["argv"]
            app.query_one("#param-gpu", Select).value = "no-gpu"
            app.action_run()
            await pilot.pause()
            assert "--no-gpu" in captured["argv"]

    asyncio.run(scenario())


def test_tui_run_wrappers_target_the_right_console_scripts(monkeypatch):
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        recorded: list[tuple] = []
        async with app.run_test() as pilot:
            await pilot.pause()
            app._run_command = lambda *args: recorded.append(args)
            app.query_one("#config", Input).value = "my.yaml"
            step = app._current[1]
            app._run_step(step, ["--rows", "5"])
            app._run_tool("delete-table", ["fe_examples_x", "--yes"])
            await pilot.pause()
        assert recorded[0] == (
            "fineweb-sample",
            "fineweb-sample",
            "fe_examples.examples.cli",
            "fineweb_sample",
            ["--rows", "5"],
        )
        assert recorded[1] == (
            "delete-table",
            "delete-table",
            "fe_examples.ops.delete_table",
            "app",
            ["fe_examples_x", "--yes", "--config", "my.yaml", "--log-level", "INFO"],
        )

    asyncio.run(scenario())


def test_tui_tools_stats_dispatches_through_run_tool(monkeypatch):
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        captured: list[tuple[str, list[str]]] = []
        async with app.run_test() as pilot:
            await pilot.pause()
            app._run_tool = lambda name, extra: captured.append((name, extra))
            tree = app.query_one("#nav", Tree)
            tree.select_node(_section(app, TOOLS).children[0])  # Stats
            await pilot.pause()
            assert app.query_one("#main", ContentSwitcher).current == "run-pane"
            assert str(app.query_one("#run", Button).label) == "Run ▶"
            assert app._current_tool == "stats"
            assert app._fields == {}  # no step form for a tool
            app.action_run()
            await pilot.pause()
            assert captured == [("stats", [])]

            # selecting a step again hands Run back to the step
            _example, step = app._current
            tree.select_node(
                next(
                    n
                    for n in _section(app, EXAMPLES).children[0].children
                    if n.data[2].key == step.key
                )
            )
            await pilot.pause()
            assert app._current_tool is None
            assert app._fields

    asyncio.run(scenario())


def test_tui_cleanup_confirms_then_dispatches(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        captured: list[tuple[str, list[str]]] = []
        async with app.run_test() as pilot:
            await pilot.pause()
            app._run_tool = lambda name, extra: captured.append((name, extra))
            app.query_one("#nav", Tree).select_node(_section(app, TOOLS).children[1])
            await pilot.pause()
            assert app._current_tool == "cleanup"

            app.action_run()
            await pilot.pause()
            assert isinstance(app.screen, ConfirmAction)
            question = _text(app.screen.query_one("#confirm-question", Static))
            assert "fe_examples_" in question and "db://test" in question
            assert captured == []

            # declining runs nothing
            app.screen.query_one("#confirm-no", Button).press()
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmAction)
            assert captured == []

            app.action_run()
            await pilot.pause()
            app.screen.query_one("#confirm-yes", Button).press()
            await pilot.pause()
            assert captured == [("cleanup", ["--yes"])]

    asyncio.run(scenario())


# --- jobs ---------------------------------------------------------------------


def _jobs_conn() -> FakeConn:
    return FakeConn(
        jobs=[
            FakeJob(
                "j-run",
                state="running",
                creation_ms=2_000_000,
                spec={"column": "embedding"},
                events_rows=[{"state": "claim_complete", "rows_processed": 10}],
            ),
            FakeJob(
                "j-fail",
                state="failed",
                creation_ms=1_000_000,
                failure=FakeFailure("execute", "ZeroDivisionError", False),
                events_rows=[{"state": "claim"}, {"state": "failed"}],
            ),
        ],
        job_tables={"j-run": "fe_examples_images", "j-fail": "fe_examples_pdfs"},
    )


def test_tui_jobs_section_lists_and_shows_a_record_end_to_end(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)
    conn = _jobs_conn()
    monkeypatch.setattr(tui_app, "connect", lambda _cfg: conn)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("j")
            await _until(pilot, lambda: len(_section(app, JOBS).children) > 1)

            jobs_node = _section(app, JOBS)
            assert jobs_node.label.plain == "Jobs — 1 running · 1 failed"
            infos = {i.job_id: i for i in conn.list_jobs()}
            assert _labels(jobs_node) == [
                "↻ refresh",
                format_job_label(infos["j-run"]),  # newest first
                format_job_label(infos["j-fail"]),
            ]
            assert app._job_tables == {
                "j-run": "fe_examples_images",
                "j-fail": "fe_examples_pdfs",
            }

            app.query_one("#nav", Tree).select_node(jobs_node.children[2])
            await _until(
                pilot, lambda: "loading" not in _text(app.query_one("#job-info"))
            )
            assert app.query_one("#main", ContentSwitcher).current == "job-pane"
            info = _text(app.query_one("#job-info", Static))
            assert "j-fail" in info and "failed" in info
            assert "fe_examples_pdfs" in info
            detail = _text(app.query_one("#job-detail-value", Static))
            assert "table:    fe_examples_pdfs" in detail
            assert (
                "failure:  phase=execute retryable=False — ZeroDivisionError" in detail
            )
            assert "state=claim" in detail and "state=failed" in detail
            assert app._current_job_terminal

            # a running job shows progress from its events and the cancel hint
            app.query_one("#nav", Tree).select_node(jobs_node.children[1])
            await _until(pilot, lambda: "j-run" in _text(app.query_one("#job-info")))
            info = _text(app.query_one("#job-info", Static))
            assert "fe_examples_images.embedding" in info
            assert "claims 1 complete · 10 rows processed" in info
            assert "x cancels" in info
            assert not app._current_job_terminal

    asyncio.run(scenario())


def test_tui_job_not_found_and_markup_safe_errors(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)
    monkeypatch.setattr(tui_app, "connect", lambda _cfg: FakeConn())

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            app.query_one("#main").current = "job-pane"
            app._select_job("ghost")
            await _until(
                pilot, lambda: "no such job" in _text(app.query_one("#job-info"))
            )
            assert "no such job on db://test" in _text(
                app.query_one("#job-info", Static)
            )

            app._show_job("j-1", None, "", True, "RuntimeError: bad [tag] here")
            await pilot.pause()
            assert "bad [tag] here" in _text(app.query_one("#job-info", Static))

            # a record with brackets in its events renders verbatim
            app._show_job(
                "j-2",
                ("finished", "t.c", "3m", "rows_assigned 9"),
                "job_id:   j-2\nevents:\n    [worker] done",
                True,
                None,
            )
            await pilot.pause()
            info = _text(app.query_one("#job-info", Static))
            assert "j-2" in info and "t.c" in info and "rows_assigned 9" in info
            assert "[worker] done" in _text(app.query_one("#job-detail-value", Static))

    asyncio.run(scenario())


def test_tui_follow_stops_when_job_reaches_terminal_state(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            app._load_job = lambda cfg, job_id, epoch=0, table=None: None
            app.query_one("#main", ContentSwitcher).current = "job-pane"
            app._current_job = "j-1"
            app._current_job_terminal = False

            app.action_toggle_follow()
            assert app._following

            app._show_job(
                "j-1", ("finished", "images.embedding", "5s", ""), "", True, None
            )
            await pilot.pause()
            assert not app._following
            assert app._follow_timer is None

            app.action_toggle_follow()
            assert not app._following

    asyncio.run(scenario())


def test_tui_run_refreshes_job_in_job_view(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        loaded: list[str] = []
        ran: list = []
        async with app.run_test() as pilot:
            await pilot.pause()
            app._load_job = lambda cfg, job_id, epoch=0, table=None: loaded.append(
                job_id
            )
            app._run_step = lambda step, argv: ran.append(step)
            app.query_one("#main").current = "job-pane"
            app._current_job = "j-7"
            app.action_run()
            await pilot.pause()
        assert loaded == ["j-7"]
        assert ran == []

    asyncio.run(scenario())


def test_tui_cancel_job_confirms_then_cancels(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)
    conn = _jobs_conn()
    monkeypatch.setattr(tui_app, "connect", lambda _cfg: conn)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            # x outside the job pane, or without a job, does nothing
            await pilot.press("x")
            assert not isinstance(app.screen, ConfirmAction)

            app._refresh_jobs()
            await _until(pilot, lambda: len(_section(app, JOBS).children) > 1)
            jobs_node = _section(app, JOBS)
            app.query_one("#nav", Tree).select_node(jobs_node.children[1])  # j-run
            await _until(pilot, lambda: "j-run" in _text(app.query_one("#job-info")))
            assert not app._current_job_terminal

            await pilot.press("x")
            await pilot.pause()
            assert isinstance(app.screen, ConfirmAction)
            question = _text(app.screen.query_one("#confirm-question", Static))
            assert question == "Cancel job j-run?"
            assert conn.cancelled == []

            app.screen.query_one("#confirm-yes", Button).press()
            await _until(pilot, lambda: conn.cancelled == ["j-run"])
            assert conn.cancelled == ["j-run"]
            # the pane reloads the (now cancelled) record
            await _until(
                pilot,
                lambda: (
                    "state:    cancelled" in _text(app.query_one("#job-detail-value"))
                ),
            )
            assert app._current_job_terminal

            # a terminal job cannot be cancelled again
            await pilot.press("x")
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmAction)

    asyncio.run(scenario())


# --- functions ----------------------------------------------------------------


def test_tui_functions_pane_lists_describes_and_drops(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)
    conn = FakeConn(
        functions=[
            fake_function_version("fe_examples.text_stats", "fv_a", gpu=False),
            fake_function_version(
                "fe_examples.minilm_embedding", "fv_b", gpu=True, packages=("torch",)
            ),
        ]
    )
    monkeypatch.setattr(tui_app, "connect", lambda _cfg: conn)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("u")
            await _until(pilot, lambda: len(_section(app, FUNCTIONS).children) > 1)
            node = _section(app, FUNCTIONS)
            assert node.label.plain == "Functions — 2"
            assert _labels(node) == [
                "↻ refresh",
                "fe_examples.minilm_embedding@fv_b  python_v2  gpu",
                "fe_examples.text_stats@fv_a  python  cpu",
            ]

            # the drop button needs a selection first
            app.query_one("#function-drop", Button).press()
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmAction)

            app.query_one("#nav", Tree).select_node(node.children[2])
            await pilot.pause()
            assert app.query_one("#main", ContentSwitcher).current == "function-pane"
            assert app._current_function == ("fe_examples.text_stats", "fv_a")
            detail = _text(app.query_one("#function-detail-value", Static))
            assert "name:      fe_examples.text_stats" in detail
            assert "version:   fv_a" in detail
            assert "text: utf8 (nullable)" in detail

            app.query_one("#function-drop", Button).press()
            await pilot.pause()
            assert isinstance(app.screen, ConfirmAction)
            question = _text(app.screen.query_one("#confirm-question", Static))
            assert question == "Drop Function fe_examples.text_stats@fv_a?"
            app.screen.query_one("#confirm-no", Button).press()
            await pilot.pause()
            assert conn.dropped_functions == []

            app.query_one("#function-drop", Button).press()
            await pilot.pause()
            app.screen.query_one("#confirm-yes", Button).press()
            await _until(pilot, lambda: bool(conn.dropped_functions))
            assert conn.dropped_functions == [("fe_examples.text_stats", "fv_a")]
            await _until(pilot, lambda: len(_section(app, FUNCTIONS).children) == 2)
            assert app._current_function is None
            assert _labels(_section(app, FUNCTIONS)) == [
                "↻ refresh",
                "fe_examples.minilm_embedding@fv_b  python_v2  gpu",
            ]

            # Run in the functions pane re-lists
            listed = _quiet_functions(monkeypatch)
            app.action_run()
            await pilot.pause()
            assert len(listed) == 1

    asyncio.run(scenario())


def test_tui_function_drop_failure_is_reported(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            app.query_one("#main").current = "function-pane"
            app._function_dropped("f", "v", False, None)
            await pilot.pause()
            assert "f@v was not found" in _text(app.query_one("#function-info"))
            app._function_dropped("f", "v", False, "RuntimeError: down")
            await pilot.pause()
            assert "RuntimeError: down" in _text(app.query_one("#function-info"))
            app._set_functions([], None)
            assert _labels(_section(app, FUNCTIONS)) == ["↻ refresh", "(no functions)"]
            app._set_functions([], "RuntimeError: boom")
            assert _labels(_section(app, FUNCTIONS))[1].startswith("⚠ RuntimeError")

    asyncio.run(scenario())


# --- retargeting ----------------------------------------------------------------


def test_tui_changing_db_uri_drops_the_previous_databases_listings(monkeypatch):
    _stub_config(monkeypatch)
    table_refreshes = _quiet_tables(monkeypatch)
    job_refreshes = _quiet_jobs(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            app._load_job = lambda cfg, job_id, epoch=0, table=None: None
            app._set_jobs([("j-a", "running   x", "fe_examples_t")], "1 running", None)
            app._set_table_names(["fe_examples_t"], ["fineweb_edu"], None)
            app._set_functions([("f", "v", "f@v  python  cpu", "detail")], None)
            app.query_one("#main", ContentSwitcher).current = "job-pane"
            app._current_job = "j-a"
            app._current_job_terminal = False
            app._current_table = "fe_examples_t"
            app._current_function = ("f", "v")
            app.action_toggle_follow()
            await pilot.pause()
            assert app._following
            assert app._job_tables == {"j-a": "fe_examples_t"}

            app.query_one("#db_uri", Input).value = "db://other"
            await pilot.pause()

            assert app._current_job is None
            assert app._current_table is None
            assert app._current_function is None
            assert app._job_tables == {}
            assert not app._following
            for index in (TABLES, JOBS, FUNCTIONS):
                assert _labels(_section(app, index)) == ["↻ refresh"]
            assert _section(app, JOBS).label.plain == "Jobs"
            assert app.sub_title == "db://other"
            # typing alone does not connect; Enter re-lists the browsed section
            assert len(job_refreshes) == 0
            app._on_target_input_submitted(None)
            await pilot.pause()
            assert len(job_refreshes) == 1
            assert len(table_refreshes) == 1  # still just the startup listing
            assert job_refreshes[0].db_uri == "db://other"

    asyncio.run(scenario())


def test_tui_late_read_from_the_previous_database_is_dropped(monkeypatch):
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            epoch = app._epoch
            app.query_one("#db_uri", Input).value = "db://other"
            await pilot.pause()

            rows = [("j-1", "finished  j-1", "t")]
            await asyncio.to_thread(
                app._post, epoch, app._set_jobs, rows, "1 finished", None
            )
            await pilot.pause()
            assert _labels(_section(app, JOBS)) == ["↻ refresh"]

            await asyncio.to_thread(
                app._post, app._epoch, app._set_jobs, rows, "", None
            )
            await pilot.pause()
            assert len(_section(app, JOBS).children) == 2

    asyncio.run(scenario())


def test_tui_unusable_target_reports_instead_of_crashing(monkeypatch):
    _quiet_tables(monkeypatch)

    def boom(*_args, **_kwargs):
        raise RuntimeError("missing required config: lancedb_api_key")

    monkeypatch.setattr(tui_app, "load_config", boom)

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            app._refresh_jobs()
            app._refresh_functions()
            await pilot.pause()
            assert any(
                "missing required config" in x for x in _labels(_section(app, JOBS))
            )
            assert any(
                "missing required config" in x
                for x in _labels(_section(app, FUNCTIONS))
            )

            app.query_one("#main", ContentSwitcher).current = "job-pane"
            app._select_job("j-1")
            await pilot.pause()
            assert "missing required config" in _text(
                app.query_one("#job-info", Static)
            )

            app.query_one("#main").current = "table-pane"
            app._open_table("fe_examples_t", "loading")
            await pilot.pause()
            assert "missing required config" in _text(app.query_one("#table-info"))

    asyncio.run(scenario())


# --- tools: delete table ----------------------------------------------------------


def _delete_tool(monkeypatch, tables: list[str]) -> FakeConn:
    _stub_config(monkeypatch)
    _quiet_tables(monkeypatch)
    conn = FakeConn({name: FakeTable(name) for name in tables})
    monkeypatch.setattr(tui_app, "connect", lambda _cfg: conn)
    return conn


async def _open_delete_tool(app, pilot):
    tree = app.query_one("#nav", Tree)
    tree.select_node(_section(app, TOOLS).children[2])
    await _until(pilot, lambda: bool(app._delete_names))


def _status(app) -> str:
    return _text(app.screen_stack[0].query_one("#delete-status", Static))


async def _press_delete(app, pilot):
    app.screen_stack[0].query_one("#delete-go", Button).press()
    for _ in range(50):
        await pilot.pause(0.05)
        if isinstance(app.screen, ConfirmDelete) or "checking" not in _status(app):
            return


def test_tui_delete_tool_lists_only_deletable_tables(monkeypatch):
    _delete_tool(
        monkeypatch,
        ["fe_examples_videos", "fineweb_edu", "other", "fe_examples_images"],
    )

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            await _open_delete_tool(app, pilot)

            assert app.query_one("#main", ContentSwitcher).current == "tool-pane"
            assert app._delete_names == ["fe_examples_images", "fe_examples_videos"]
            options = app.query_one("#delete-list", OptionList)
            assert options.option_count == 2

            options.focus()
            app.post_message(
                OptionList.OptionSelected(options, options.get_option_at_index(1), 1)
            )
            await pilot.pause()
            assert app.query_one("#delete-name", Input).value == "fe_examples_videos"

    asyncio.run(scenario())


def test_tui_delete_tool_confirms_before_dropping(monkeypatch):
    conn = _delete_tool(monkeypatch, ["fe_examples_videos", "fe_examples_images"])

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            await _open_delete_tool(app, pilot)

            app.query_one("#delete-name", Input).value = "fe_examples_videos"
            await _press_delete(app, pilot)

            assert isinstance(app.screen, ConfirmDelete)
            question = _text(app.screen.query_one("#confirm-question", Static))
            assert question == "Are you sure you want to delete fe_examples_videos?"
            assert conn.dropped == []

            app.screen.query_one("#confirm-yes", Button).press()
            # the worker drops, then posts the status line back to the UI
            await _until(pilot, lambda: "dropped" in _status(app))
            assert conn.dropped == ["fe_examples_videos"]
            assert "dropped fe_examples_videos" in _status(app)

    asyncio.run(scenario())


def test_tui_delete_tool_cancel_drops_nothing(monkeypatch):
    conn = _delete_tool(monkeypatch, ["fe_examples_videos"])

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            await _open_delete_tool(app, pilot)
            app.query_one("#delete-name", Input).value = "fe_examples_videos"
            await _press_delete(app, pilot)
            app.screen.query_one("#confirm-no", Button).press()
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmDelete)
            assert conn.dropped == []

    asyncio.run(scenario())


def test_tui_delete_tool_refuses_shared_and_unprefixed_tables(monkeypatch):
    conn = _delete_tool(monkeypatch, ["fe_examples_videos", "fineweb_edu", "other"])

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            await _open_delete_tool(app, pilot)

            app.query_one("#delete-name", Input).value = "fineweb_edu"
            app.query_one("#delete-go", Button).press()
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmDelete)
            assert "fineweb_edu is a shared table" in _status(app)

            app.query_one("#delete-name", Input).value = "other"
            app.query_one("#delete-go", Button).press()
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmDelete)
            assert "other is not an example table (prefix 'fe_examples_')" in _status(
                app
            )
            assert conn.dropped == []

    asyncio.run(scenario())


def test_tui_delete_tool_refuses_an_unknown_table(monkeypatch):
    conn = _delete_tool(monkeypatch, ["fe_examples_videos"])

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            await _open_delete_tool(app, pilot)

            app.query_one("#delete-name", Input).value = "fe_examples_nope"
            await _press_delete(app, pilot)
            assert not isinstance(app.screen, ConfirmDelete)
            assert "no table named 'fe_examples_nope'" in _status(app)
            assert conn.dropped == []

            app.query_one("#delete-name", Input).value = "   "
            app.query_one("#delete-go", Button).press()
            await pilot.pause()
            assert not isinstance(app.screen, ConfirmDelete)
            assert "pick a table" in _status(app)

    asyncio.run(scenario())


def test_tui_delete_tool_sees_a_table_recreated_since_the_last_refresh(monkeypatch):
    conn = _delete_tool(monkeypatch, ["fe_examples_images"])

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            await _open_delete_tool(app, pilot)

            app.query_one("#delete-name", Input).value = "fe_examples_images"
            await _press_delete(app, pilot)
            app.screen.query_one("#confirm-yes", Button).press()
            await _until(pilot, lambda: bool(conn.dropped))
            assert conn.dropped == ["fe_examples_images"]
            await _until(pilot, lambda: app._delete_names == [])

            conn.tables["fe_examples_images"] = FakeTable()
            app.query_one("#delete-name", Input).value = "fe_examples_images"
            await _press_delete(app, pilot)
            assert isinstance(app.screen, ConfirmDelete)
            app.screen.query_one("#confirm-yes", Button).press()
            await _until(pilot, lambda: len(conn.dropped) == 2)
            assert conn.dropped == ["fe_examples_images", "fe_examples_images"]

    asyncio.run(scenario())


def test_tui_delete_tool_is_relisted_when_the_database_changes(monkeypatch):
    _delete_tool(monkeypatch, ["fe_examples_videos"])

    async def scenario() -> None:
        app = ExamplesTUI()
        async with app.run_test() as pilot:
            await pilot.pause()
            await _open_delete_tool(app, pilot)
            app.query_one("#delete-name", Input).value = "fe_examples_videos"

            relisted: list = []
            app._list_delete_tables = lambda cfg, epoch=0: relisted.append(cfg)
            app.query_one("#db_uri", Input).value = "db://other"
            await pilot.pause()
            assert app._delete_names == []
            assert app.query_one("#delete-name", Input).value == ""
            assert app.query_one("#delete-list", OptionList).option_count == 0
            app._on_target_input_submitted(None)
            await pilot.pause()
            assert len(relisted) == 1

    asyncio.run(scenario())


def test_confirm_action_widgets_and_escape(monkeypatch):
    _quiet_tables(monkeypatch)

    async def scenario() -> None:
        app = ExamplesTUI()
        results: list = []
        async with app.run_test() as pilot:
            await pilot.pause()
            app.push_screen(
                ConfirmAction(
                    "Do it?", "detail [x]", "Go", "warning", cancel_label="Nah"
                ),
                results.append,
            )
            await pilot.pause()
            assert _text(app.screen.query_one("#confirm-question", Static)) == "Do it?"
            assert str(app.screen.query_one("#confirm-yes", Button).label) == "Go"
            assert str(app.screen.query_one("#confirm-no", Button).label) == "Nah"
            await pilot.press("escape")
            await pilot.pause()
            assert results == [False]

    asyncio.run(scenario())


def test_status_styles_and_labels_are_normalized():
    info = FakeJobInfo("j", "t", state="Succeeded")
    assert format_job_label(info).startswith("finished")
    assert set(tui_app._STATUS_STYLES) == {"running", "finished", "failed", "cancelled"}
    assert isinstance(Text("x"), Text)

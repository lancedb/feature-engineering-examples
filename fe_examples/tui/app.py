"""Textual TUI: browse tables, jobs and Functions; run the example steps and ops tools.

The left nav has five sections:

* **Tables** — a read-only viewer, and the view the app opens on (with a fresh
  listing). It lists the prefixed example tables plus the shared ``fineweb_edu``;
  selecting one shows a sample of its rows in a data grid, with computed/Function
  columns marked ``ƒ``. The filter box is a plain SQL ``where`` (e.g.
  ``embedding IS NULL``) applied to both the count and the sample.
* **Jobs** — the server-side jobs the ``jobs`` CLI reads. *Refresh* lists them
  newest-first across every state; selecting one shows its full record (spec,
  result, failure, events); ``f`` follows a running job, ``x`` cancels it.
* **Functions** — the Function catalog (``functions`` CLI): every registered
  version with its signature and runtime, and a *Drop version* button.
* **Tools** — the ops CLIs that *change* or scan the database: **Stats** and
  **Cleanup** stream their output into the run log (Cleanup confirms first);
  **Delete Table** picks one example table and confirms the drop in a modal.
* **Examples** — a tree of examples → steps (from the registry). Selecting a step
  shows its description and a form built from its ``Param`` spec; **Run** launches
  the step's generated CLI in a subprocess and streams its output.

Steps and tools run as a subprocess so their logging and progress output go to
a real stdout; lines are streamed through a thread-safe queue drained by a UI
timer. Table, job and catalog reads run in worker threads and post one update
back to the UI thread.

Table names, job ids and Function versions are scoped to one database, so the
config/db_uri controls define which database everything on screen came from.
Changing either retargets the app: listings are dropped and in-flight reads from
the old database are discarded on arrival (see ``_retarget`` and ``_post``).
"""

from __future__ import annotations

import queue
from pathlib import Path
from typing import Any, ClassVar

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    ContentSwitcher,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    Markdown,
    OptionList,
    RichLog,
    Select,
    Static,
    Switch,
    Tree,
)

from fe_examples.core.common import connect, format_cell
from fe_examples.core.config import load_config
from fe_examples.core.jobs import (
    TERMINAL_STATUSES,
    age,
    fetch_events,
    format_detail,
    format_job_label,
    job_status,
    job_table,
    job_target,
    progress_summary,
    sort_newest_first,
    status_counts,
)
from fe_examples.core.jobs import (
    job_id as job_id_of,
)
from fe_examples.core.spec import Example, Param, Step
from fe_examples.core.tables import (
    computed_columns,
    deletable_tables,
    example_tables,
    is_protected,
    schema_lines,
)
from fe_examples.examples import all_examples
from fe_examples.ops.functions import (
    format_function_detail,
    function_name,
    function_namespace,
    function_state,
    function_version,
    newest_first,
)
from fe_examples.tui.forms import field_id, initial_text

_LEVELS = [(lvl, lvl) for lvl in ("INFO", "DEBUG", "WARNING", "ERROR")]
_GPU_CHOICES = [("--gpu (GPU worker)", "gpu"), ("--no-gpu (CPU worker)", "no-gpu")]
_TABLE_ROW_LIMIT = 100
_JOB_LIST_LIMIT = 50
# Follow interval for a non-terminal job: a re-read of the job record and its
# events — the same poll `jobs tail` does.
_JOB_POLL_SECONDS = 3.0

_DETAIL_PLACEHOLDER = "select a cell to see its full value"
_JOB_PLACEHOLDER = "select a job on the left (press [b]j[/b] to list them)"
_TABLE_PLACEHOLDER = "select a table on the left (press [b]t[/b] to list them)"
_FUNCTION_PLACEHOLDER = "select a Function on the left (press [b]u[/b] to list them)"
_DELETE_PLACEHOLDER = "press [b]Refresh ⟳[/b] to list the example tables"

# Tools that run an ops CLI into the log pane: name → (title, description).
_TOOLS: dict[str, tuple[str, str]] = {
    "stats": (
        "Stats",
        "Summarize every example table: rows, version, schema with `ƒ` markers on "
        "computed columns, how many rows each has filled, and a few samples. "
        "Read-only — press **Run ▶** to (re)run `uv run stats`.",
    ),
    "cleanup": (
        "Cleanup",
        "Drop **every** example table (the ones carrying the config `table_prefix`). "
        "The shared `fineweb_edu` is never touched. Press **Run ▶**; a confirmation "
        "comes first, then `uv run cleanup --yes` streams here.",
    ),
}


def _detail_text(value: Any) -> str:
    """The complete, untruncated rendering of one cell for the detail pane."""
    if value is None:
        return "(null)"
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    return str(value)


# Job status is the first thing you look for in a list of jobs, so it carries
# the only colour in the pane. Values are rich styles, applied via Text.assemble
# rather than markup — see _show_job.
_STATUS_STYLES = {
    "running": "cyan",
    "finished": "green",
    "failed": "bold red",
    "cancelled": "yellow",
}


def _function_label(fv: Any) -> str:
    """Nav leaf for a Function version: ``name@version  namespace  state``.

    0.41 catalogs no longer report the runtime, so the GPU marker that used to
    sit here is not available; the OCI image identifies the environment and is
    shown in the detail pane.
    """
    return (
        f"{function_name(fv)}@{function_version(fv)}  "
        f"{function_namespace(fv)}  {function_state(fv)}"
    )


class ConfirmAction(ModalScreen[bool]):
    """An "are you sure?" gate in front of a destructive action.

    A modal rather than an inline prompt: dropping a table, cancelling a job or
    dropping a Function version cannot be undone, so it should interrupt rather
    than sit as another control the eye can skip past. Dismisses ``True`` only
    if the action button is pressed; the other button and Escape dismiss ``False``.
    """

    BINDINGS: ClassVar = [("escape", "cancel", "Cancel")]

    def __init__(
        self,
        question: str,
        detail: str,
        button_label: str = "Confirm",
        variant: str = "error",
        *,
        cancel_label: str = "Cancel",
    ) -> None:
        super().__init__()
        self._question = question
        self._detail = detail
        self._button_label = button_label
        self._variant = variant
        self._cancel_label = cancel_label

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            # Text, not markup: table names and job ids are server-supplied
            # strings, and a stray bracket would otherwise parse as a tag.
            yield Static(Text(self._question), id="confirm-question")
            yield Static(Text(self._detail), classes="field-label")
            with Horizontal(id="confirm-buttons"):
                yield Button(self._cancel_label, id="confirm-no")
                yield Button(
                    self._button_label,
                    variant=self._variant,  # type: ignore[arg-type]
                    id="confirm-yes",
                )

    @on(Button.Pressed, "#confirm-yes")
    def _on_yes(self, _event: Button.Pressed) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#confirm-no")
    def _on_no(self, _event: Button.Pressed) -> None:
        self.dismiss(False)

    def action_cancel(self) -> None:
        self.dismiss(False)


class ConfirmDelete(ConfirmAction):
    """The confirmation in front of a table drop."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f"Are you sure you want to delete {name}?",
            "This permanently drops the table and every row in it.",
            "Delete",
            "error",
        )


class ExamplesTUI(App):
    """Interactive runner + database browser for the feature-engineering examples."""

    CSS = """
    #body { height: 1fr; }
    #nav { width: 44; border-right: solid $panel; }
    #right { padding: 0 1; }
    #controls { height: auto; padding: 1 0; }
    #controls Select { width: 20; }
    #controls Input { width: 1fr; }
    #main { height: 1fr; }
    #desc { height: auto; max-height: 45%; border-bottom: solid $panel; }
    #form { height: 1fr; padding: 0 1; }
    #log { height: 40%; border-top: solid $panel; }
    #table-info { height: auto; padding: 0 0 1 0; color: $text-muted; }
    #table-view { height: 1fr; }
    #cell-detail { height: auto; min-height: 8; max-height: 60%;
                   border-top: solid $panel; padding: 0 1; }
    #cell-detail.expanded { min-height: 60%; max-height: 85%; }
    #job-info { height: auto; padding: 0 0 1 0; }
    #job-detail { height: 1fr; border-top: solid $panel; padding: 0 1; }
    #function-info { height: auto; padding: 0 0 1 0; }
    #function-detail { height: 1fr; border-top: solid $panel; padding: 0 1; }
    #function-actions { height: auto; padding: 1 0; }
    #delete-info { height: auto; padding: 0 0 1 0; color: $text-muted; }
    #delete-list { height: 1fr; border: solid $panel; }
    #delete-actions { height: auto; padding: 1 0; }
    #delete-actions Input { width: 1fr; margin-right: 1; }
    #delete-status { height: auto; min-height: 1; }
    ConfirmAction { align: center middle; }
    #confirm-box { width: 72; height: auto; padding: 1 2;
                   border: thick $error; background: $surface; }
    #confirm-question { text-style: bold; }
    #confirm-buttons { height: auto; align-horizontal: right; padding-top: 1; }
    #confirm-buttons Button { margin-left: 1; }
    .field-label { color: $text-muted; }
    """

    BINDINGS: ClassVar = [
        ("r", "run", "Run / refresh"),
        ("t", "refresh_tables", "List tables"),
        ("j", "refresh_jobs", "List jobs"),
        ("u", "refresh_functions", "List functions"),
        ("f", "toggle_follow", "Follow job"),
        ("x", "cancel_job", "Cancel job"),
        ("d", "toggle_detail", "Detail size"),
        ("q", "quit", "Quit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._examples = all_examples()
        self._current: tuple[Example, Step] | None = None
        self._current_tool: str | None = None
        self._fields: dict[str, tuple[Param, object]] = {}
        self._gpu_select: Select | None = None
        self._log_queue: queue.Queue[str] = queue.Queue()
        self._tables_node = None
        self._current_table: str | None = None
        # Raw rows behind the grid: cells render truncated via format_cell,
        # so the detail pane resolves full values from these by coordinate.
        self._table_cols: list[str] = []
        self._table_rows: list[dict] = []
        self._tools_node = None
        # The delete tool's own listing — what it will accept as a target, so a
        # typed name is checked against the same set the list offers.
        self._delete_names: list[str] = []
        self._jobs_node = None
        # Table per job id from the listing: a Job handle carries no table.
        self._job_tables: dict[str, str] = {}
        self._current_job: str | None = None
        self._current_job_terminal = True
        self._following = False
        self._follow_timer = None
        self._functions_node = None
        self._current_function: tuple[str, str] | None = None
        # Which database the panes were read from, and a counter bumped every
        # time that changes. Matches the control defaults in compose().
        self._target: tuple[str, str] = ("", "")
        self._epoch = 0

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="body"):
            yield Tree("nav", id="nav")
            with Vertical(id="right"):
                with Horizontal(id="controls"):
                    yield Input(placeholder="config.yaml (optional)", id="config")
                    yield Input(placeholder="db_uri override (optional)", id="db_uri")
                    yield Select(
                        _LEVELS, value="INFO", allow_blank=False, id="log_level"
                    )
                    yield Button("Refresh ⟳", variant="success", id="run")
                with ContentSwitcher(initial="table-pane", id="main"):
                    with Vertical(id="run-pane"):
                        yield Markdown(
                            "# feature-engineering-examples\n\nSelect a step on the left.",
                            id="desc",
                        )
                        yield VerticalScroll(id="form")
                        yield RichLog(id="log", highlight=True, markup=True, wrap=True)
                    with Vertical(id="table-pane"):
                        yield Static(_TABLE_PLACEHOLDER, id="table-info")
                        yield Input(
                            placeholder=(
                                "where: SQL filter, e.g. embedding IS NULL "
                                "(Enter to apply)"
                            ),
                            id="table-filter",
                        )
                        yield DataTable(id="table-view", zebra_stripes=True)
                        with VerticalScroll(id="cell-detail"):
                            yield Static(_DETAIL_PLACEHOLDER, id="cell-value")
                    with Vertical(id="job-pane"):
                        yield Static(_JOB_PLACEHOLDER, id="job-info")
                        with VerticalScroll(id="job-detail"):
                            yield Static("", id="job-detail-value")
                    with Vertical(id="function-pane"):
                        yield Static(_FUNCTION_PLACEHOLDER, id="function-info")
                        with VerticalScroll(id="function-detail"):
                            yield Static("", id="function-detail-value")
                        with Horizontal(id="function-actions"):
                            yield Button(
                                "Drop version", variant="error", id="function-drop"
                            )
                    with Vertical(id="tool-pane"):
                        yield Static(_DELETE_PLACEHOLDER, id="delete-info")
                        yield OptionList(id="delete-list")
                        with Horizontal(id="delete-actions"):
                            yield Input(
                                placeholder=(
                                    "table to delete — pick one above, "
                                    "or type its name and press Enter"
                                ),
                                id="delete-name",
                            )
                            yield Button("Delete", variant="error", id="delete-go")
                        yield Static("", id="delete-status")
        yield Footer()

    async def on_mount(self) -> None:
        # Drain queued log lines onto the RichLog on the UI thread (10 Hz).
        self.set_interval(0.1, self._drain_log)
        self._target = self._target_key()
        self._show_target()
        tree = self.query_one("#nav", Tree)
        tree.show_root = False
        tree.root.expand()

        # Tables lead the nav: after a run, inspecting data is the more
        # frequent destination than re-running.
        self._tables_node = tree.root.add("Tables", expand=True)
        self._tables_node.add_leaf("↻ refresh", data=("tables-refresh",))

        # Jobs and Functions are listed on demand (unlike Tables) so startup
        # opens exactly one connection.
        self._jobs_node = tree.root.add("Jobs", expand=True)
        self._jobs_node.add_leaf("↻ refresh", data=("jobs-refresh",))

        self._functions_node = tree.root.add("Functions", expand=True)
        self._functions_node.add_leaf("↻ refresh", data=("functions-refresh",))

        # Tools sits above Examples, not below: the examples tree is long
        # enough to push anything after it off a normal terminal.
        self._tools_node = tree.root.add("Tools", expand=True)
        self._tools_node.add_leaf("Stats", data=("tool", "stats"))
        self._tools_node.add_leaf("Cleanup", data=("tool", "cleanup"))
        self._tools_node.add_leaf("Delete Table", data=("tool", "delete-table"))

        examples = tree.root.add("Examples", expand=True)
        first: tuple[Example, Step] | None = None
        for ex in self._examples:
            node = examples.add(ex.title, data=("example", ex), expand=True)
            for step in ex.steps:
                node.add_leaf(step.key, data=("step", ex, step))
                if first is None:
                    first = (ex, step)

        if first is not None:
            # Pre-populate the run pane so the first step-click is instant…
            await self._select(*first)
        # …but land on the Tables view with a fresh listing: inspecting data
        # is the primary entry point; the run pane is one step-click away.
        self._refresh_tables()

    # --- selection --------------------------------------------------------

    @on(Tree.NodeSelected)
    async def _on_node_selected(self, event: Tree.NodeSelected) -> None:
        data = event.node.data
        if not data:
            return
        kind = data[0]
        # Navigating away from the job view stops the poll: no background
        # re-connecting for a pane nobody is looking at.
        if kind not in ("job", "jobs-refresh"):
            self._stop_follow()
        switcher = self.query_one("#main", ContentSwitcher)
        run_button = self.query_one("#run", Button)
        if kind == "step":
            switcher.current = "run-pane"
            run_button.label = "Run ▶"
            await self._select(data[1], data[2])
        elif kind == "example":
            switcher.current = "run-pane"
            run_button.label = "Run ▶"
            ex = data[1]
            self.query_one("#desc", Markdown).update(
                f"# {ex.title}\n\n{ex.description}"
            )
        elif kind == "jobs-refresh":
            self._refresh_jobs()
        elif kind == "job":
            switcher.current = "job-pane"
            run_button.label = "Refresh ⟳"
            self._select_job(data[1])
        elif kind == "functions-refresh":
            self._refresh_functions()
        elif kind == "function":
            switcher.current = "function-pane"
            run_button.label = "Refresh ⟳"
            self._show_function(data[1], data[2], data[3])
        elif kind == "tool" and data[1] == "delete-table":
            switcher.current = "tool-pane"
            run_button.label = "Refresh ⟳"
            self._refresh_delete_tables()
        elif kind == "tool":
            switcher.current = "run-pane"
            run_button.label = "Run ▶"
            await self._select_tool(data[1])
        elif kind == "tables-refresh":
            self._refresh_tables()
        elif kind == "table":
            switcher.current = "table-pane"
            run_button.label = "Refresh ⟳"
            self._open_table(data[1], "loading")

    async def _select(self, example: Example, step: Step) -> None:
        self._current = (example, step)
        self._current_tool = None
        hints = []
        if step.gpu:
            hints.append(
                "_Model Function — `--gpu` registers it for a GPU worker "
                "(default: the config `gpu` marker)._"
            )
        if step.requires:
            hints.append(f"_Requires: {step.requires}._")
        hint_text = ("\n\n" + "  \n".join(hints)) if hints else ""
        self.query_one("#desc", Markdown).update(
            f"# {example.title} → {step.title}\n\n{step.description}{hint_text}"
        )
        await self._build_form(step)

    async def _select_tool(self, name: str) -> None:
        """Show an ops tool in the run pane; Run dispatches it."""
        self._current_tool = name
        title, description = _TOOLS[name]
        self.query_one("#desc", Markdown).update(f"# Tools → {title}\n\n{description}")
        form = self.query_one("#form", VerticalScroll)
        await form.remove_children()
        self._fields = {}
        self._gpu_select = None

    async def _build_form(self, step: Step) -> None:
        form = self.query_one("#form", VerticalScroll)
        # Await removal so the old field ids are gone before we mount new ones.
        await form.remove_children()
        self._fields = {}
        self._gpu_select = None
        widgets: list[object] = []
        if step.gpu:
            widgets.append(
                Label(
                    "gpu — worker class for the model Function", classes="field-label"
                )
            )
            self._gpu_select = Select(
                _GPU_CHOICES, prompt="config default", allow_blank=True, id="param-gpu"
            )
            widgets.append(self._gpu_select)
        for param in step.params:
            wid = field_id(param)
            widgets.append(Label(f"{param.name} — {param.help}", classes="field-label"))
            if param.type is bool:
                widget: object = Switch(value=bool(param.default), id=wid)
            elif param.choices is not None:
                widget = Select(
                    [(c, c) for c in param.choices],
                    value=param.default,
                    allow_blank=False,
                    id=wid,
                )
            else:
                widget = Input(value=initial_text(param), id=wid)
            widgets.append(widget)
            self._fields[param.name] = (param, widget)
        if widgets:
            await form.mount(*widgets)  # type: ignore[arg-type]

    # --- connection target ------------------------------------------------

    @on(Input.Changed, "#config")
    @on(Input.Changed, "#db_uri")
    def _on_target_input_changed(self, _event: Input.Changed) -> None:
        # Half-typed text is not a finished choice: forget the old database's
        # listings, but don't open a connection on every keystroke. Enter does
        # that, below.
        self._retarget()

    @on(Input.Submitted, "#config")
    @on(Input.Submitted, "#db_uri")
    def _on_target_input_submitted(self, _event: Input.Submitted) -> None:
        self._retarget()
        self._refresh_browsed_section()

    def _refresh_browsed_section(self) -> None:
        """List whichever section is on screen for the newly selected database."""
        pane = self.query_one("#main", ContentSwitcher).current
        if pane == "job-pane":
            self._refresh_jobs()
        elif pane == "function-pane":
            self._refresh_functions()
        elif pane == "tool-pane":
            self._refresh_delete_tables()
        else:
            self._refresh_tables()

    def _target_key(self) -> tuple[str, str]:
        """Identity of the database the controls currently point at."""
        return (
            self.query_one("#config", Input).value.strip(),
            self._db_uri_override() or "",
        )

    def _retarget(self) -> bool:
        """Notice a change of database; return whether one happened.

        Table names, job ids and Function versions belong to a single database,
        so once the target moves everything on screen describes somewhere else.
        Rather than let that stale state be acted on, the listings are dropped
        and the reads still in flight are marked stale.
        """
        key = self._target_key()
        if key == self._target:
            return False
        self._target = key
        self._epoch += 1
        self._forget_browsed()
        self._show_target()
        return True

    def _show_target(self) -> None:
        """Name the selected database in the header, so it is never a guess."""
        config, db_uri = self._target
        self.sub_title = " · ".join(p for p in (db_uri, config) if p) or "config.yaml"

    def _forget_browsed(self) -> None:
        """Reset the nav sections and viewer panes to "nothing read yet"."""
        self._stop_follow()
        self._current_job = None
        self._current_job_terminal = True
        self._job_tables = {}
        self._current_table = None
        self._current_function = None
        self._table_cols, self._table_rows = [], []
        self._reset_section(self._tables_node, "tables-refresh")
        self._reset_section(self._jobs_node, "jobs-refresh", label="Jobs")
        self._reset_section(self._functions_node, "functions-refresh")
        self.query_one("#table-info", Static).update(_TABLE_PLACEHOLDER)
        self.query_one("#table-view", DataTable).clear(columns=True)
        self.query_one("#cell-value", Static).update(_DETAIL_PLACEHOLDER)
        self.query_one("#job-info", Static).update(_JOB_PLACEHOLDER)
        self.query_one("#job-detail-value", Static).update("")
        self.query_one("#function-info", Static).update(_FUNCTION_PLACEHOLDER)
        self.query_one("#function-detail-value", Static).update("")
        self._clear_delete_tool()

    def _clear_delete_tool(self) -> None:
        """Empty the delete tool — its listing named the previous database."""
        self._delete_names = []
        self._pane("#delete-list", OptionList).clear_options()
        self._pane("#delete-name", Input).value = ""
        self._pane("#delete-info", Static).update(_DELETE_PLACEHOLDER)
        self._pane("#delete-status", Static).update("")

    def _post(self, epoch: int, callback, *args) -> None:
        """Hand a worker's result to the UI unless the target moved under it."""
        if epoch == self._epoch:
            self.call_from_thread(callback, *args)

    def _db_uri_override(self) -> str | None:
        return self.query_one("#db_uri", Input).value.strip() or None

    def _build_cfg(self):
        """Build a Config from the current global controls (main thread)."""
        config = self.query_one("#config", Input).value.strip()
        return load_config(
            Path(config) if config else None, db_uri_override=self._db_uri_override()
        )

    def _cfg(self):
        """``(config, None)`` from the controls, or ``(None, message)``.

        ``load_config`` rejects a target it can't use — no config.yaml, or one
        missing credentials. The complaint belongs on the pane the user is
        looking at, not in a crash dialog, so callers render it where the
        result would have gone.
        """
        try:
            return self._build_cfg(), None
        except Exception as exc:  # noqa: BLE001 - surface to the caller's pane
            return None, f"{type(exc).__name__}: {exc}"

    # --- table viewer -----------------------------------------------------

    def action_refresh_tables(self) -> None:
        self._refresh_tables()

    def _refresh_tables(self) -> None:
        """List the database's example tables into the nav."""
        cfg, err = self._cfg()
        if err:
            self._set_table_names([], [], err)
        else:
            self._list_tables(cfg, self._epoch)

    def _open_table(self, name: str, note: str) -> None:
        """Show one table, loading its rows in the background."""
        self._current_table = name
        cfg, err = self._cfg()
        if err:
            self._show_table(name, [], [], 0, err)
            return
        self.query_one("#table-info", Static).update(f"{note} {name}…")
        self._load_table(cfg, name, self._where(), self._epoch)

    def _where(self) -> str | None:
        """The SQL ``where`` typed into the filter box, or ``None``."""
        return self.query_one("#table-filter", Input).value.strip() or None

    @on(Input.Submitted, "#table-filter")
    def _on_filter_submitted(self, _event: Input.Submitted) -> None:
        if self._current_table:
            self._open_table(self._current_table, "filtering")

    @work(thread=True, group="listing", exclusive=True)
    def _list_tables(self, cfg, epoch: int = 0) -> None:
        try:
            names = list(connect(cfg).table_names())
            prefixed, shared = example_tables(names, cfg)
            err = None
        except Exception as exc:  # noqa: BLE001 - surface to the tree
            prefixed, shared, err = [], [], f"{type(exc).__name__}: {exc}"
        self._post(epoch, self._set_table_names, prefixed, shared, err)

    def _reset_section(self, node, kind: str, label: str | None = None) -> None:
        """Empty a nav section back to just its refresh leaf."""
        if node is None:
            return
        node.remove_children()
        if label is not None:
            node.set_label(label)
        node.add_leaf("↻ refresh", data=(kind,))
        node.expand()

    def _set_table_names(
        self, names: list[str], shared: list[str], err: str | None
    ) -> None:
        node = self._tables_node
        if node is None:
            return
        self._reset_section(node, "tables-refresh")
        if err:
            node.add_leaf(f"⚠ {err[:48]}", data=None)
        elif not names and not shared:
            node.add_leaf("(no tables)", data=None)
        else:
            for name in names:
                node.add_leaf(name, data=("table", name))
            for name in shared:
                node.add_leaf(f"{name} (shared)", data=("table", name))
        node.expand()

    # Detail loads and section listings run in separate exclusive groups: a
    # cancel reloads the job *and* re-lists the section, and the second worker
    # must not cancel the first.
    @work(thread=True, group="detail", exclusive=True)
    def _load_table(
        self, cfg, name: str, where: str | None = None, epoch: int = 0
    ) -> None:
        where = (where or "").strip() or None
        version: int | None = None
        n_versions: int | None = None
        computed: list[str] = []
        schema_text = ""
        try:
            table = connect(cfg).open_table(name)
            schema = table.schema
            cols = list(schema.names)
            marks = computed_columns(schema)
            computed = list(marks)
            schema_text = "\n".join(schema_lines(schema, marks))
            total = table.count_rows(where) if where else table.count_rows()
            query = table.search()
            if where:
                query = query.where(where)
            rows = query.select(cols).limit(_TABLE_ROW_LIMIT).to_list()
            try:
                version = table.version
                n_versions = len(table.list_versions())
            except Exception:  # noqa: BLE001 - versions are decoration
                pass
            err = None
        except Exception as exc:  # noqa: BLE001 - surface to the info line
            cols, rows, total, err = [], [], 0, f"{type(exc).__name__}: {exc}"
        self._post(
            epoch,
            self._show_table,
            name,
            cols,
            rows,
            total,
            err,
            where,
            computed,
            version,
            n_versions,
            schema_text,
        )

    def _show_table(
        self,
        name: str,
        cols: list[str],
        rows: list[dict],
        total: int,
        err: str | None,
        where: str | None = None,
        computed: list[str] | None = None,
        version: int | None = None,
        n_versions: int | None = None,
        schema_text: str = "",
    ) -> None:
        info = self.query_one("#table-info", Static)
        grid = self.query_one("#table-view", DataTable)
        grid.clear(columns=True)
        self._table_cols, self._table_rows = list(cols), list(rows)
        computed = list(computed or [])
        # The schema stands in for the detail pane until a cell is highlighted.
        self.query_one("#cell-value", Static).update(
            Text(schema_text) if schema_text else _DETAIL_PLACEHOLDER
        )
        if err:
            info.update(Text(f"{name}: {err}", style="red"))
            return
        line = Text.assemble(
            (name, "bold"),
            f" — {total} rows × {len(cols)} cols (showing {len(rows)})",
        )
        if version is not None:
            line.append(f" · v{version}")
            if n_versions is not None:
                line.append(f" ({n_versions} versions)")
        line.append(f" · {len(computed)} computed")
        if where:
            line.append(f" · where {where}", style="italic")
        info.update(line)
        if cols:
            grid.add_columns(
                *[
                    Text(f"ƒ {c}", style="bold magenta") if c in computed else c
                    for c in cols
                ]
            )
        for row in rows:
            grid.add_row(*[format_cell(row.get(c)) for c in cols])

    def action_toggle_detail(self) -> None:
        """Grow the cell-detail pane for reading long values (tracebacks)."""
        self.query_one("#cell-detail", VerticalScroll).toggle_class("expanded")

    @on(DataTable.CellHighlighted, "#table-view")
    def _on_cell_highlighted(self, event: DataTable.CellHighlighted) -> None:
        """Show the highlighted cell's full value under the grid.

        Only once the grid has focus: adding rows highlights cell (0, 0) on its
        own, and that must not replace the schema the pane shows until the user
        actually moves onto a cell.
        """
        if not event.data_table.has_focus:
            return
        row, col = event.coordinate
        if not (0 <= row < len(self._table_rows) and 0 <= col < len(self._table_cols)):
            return
        column = self._table_cols[col]
        value = self._table_rows[row].get(column)
        # Text (not markup) so brackets in values render literally.
        self.query_one("#cell-value", Static).update(
            Text.assemble((column, "bold"), "\n", _detail_text(value))
        )

    # --- jobs viewer ------------------------------------------------------

    def action_refresh_jobs(self) -> None:
        self._refresh_jobs()

    def _refresh_jobs(self) -> None:
        """List the database's jobs into the nav."""
        cfg, err = self._cfg()
        if err:
            self._set_jobs([], "", err)
        else:
            self._list_jobs(cfg, self._epoch)

    @work(thread=True, group="listing", exclusive=True)
    def _list_jobs(self, cfg, epoch: int = 0) -> None:
        try:
            # Every state, not just the running ones the CLI defaults to: in a
            # browser the interesting job is usually the one that already
            # finished (or failed).
            infos = sort_newest_first(list(connect(cfg).list_jobs()))
            tally = status_counts(infos)
            rows = [
                (job_id_of(info), format_job_label(info), job_table(info))
                for info in infos[:_JOB_LIST_LIMIT]
            ]
            err = None
        except Exception as exc:  # noqa: BLE001 - surface to the tree
            rows, tally, err = [], "", f"{type(exc).__name__}: {exc}"
        self._post(epoch, self._set_jobs, rows, tally, err)

    def _set_jobs(
        self, rows: list[tuple[str, str, str]], tally: str, err: str | None
    ) -> None:
        node = self._jobs_node
        if node is None:
            return
        self._reset_section(
            node, "jobs-refresh", f"Jobs — {tally}" if tally else "Jobs"
        )
        if err:
            node.add_leaf(f"⚠ {err[:48]}", data=None)
        elif not rows:
            node.add_leaf("(no jobs)", data=None)
        else:
            for jid, label, table in rows:
                if table and table != "-":
                    self._job_tables[jid] = table
                node.add_leaf(label, data=("job", jid))
        node.expand()

    def _select_job(self, job_id: str) -> None:
        """Show one job's record, loading it in the background."""
        self._current_job = job_id
        cfg, err = self._cfg()
        if err:
            self._show_job(job_id, None, "", True, err)
            return
        self.query_one("#job-info", Static).update(f"loading job {job_id}…")
        self._load_job(cfg, job_id, self._epoch, self._job_tables.get(job_id))

    @work(thread=True, group="detail", exclusive=True)
    def _load_job(
        self, cfg, job_id: str, epoch: int = 0, table: str | None = None
    ) -> None:
        try:
            job = connect(cfg).open_job(job_id)
            status = job_status(job)
            events = fetch_events(job, limit=1000)
            summary = (
                status,
                job_target(job, table),
                age(job),
                progress_summary(job, events),
            )
            # No events_limit: the CLI truncates because a terminal dump is
            # expensive, but this pane scrolls — show the whole log.
            detail = format_detail(job, events, events_limit=None, table=table)
            terminal = status in TERMINAL_STATUSES
            err = None
        except ValueError:  # JobNotFoundError
            summary, detail, terminal = None, "", True
            err = f"no such job on {cfg.db_uri}"
        except Exception as exc:  # noqa: BLE001 - surface to the info line
            summary, detail, terminal = None, "", True
            err = f"{type(exc).__name__}: {exc}"
        self._post(epoch, self._show_job, job_id, summary, detail, terminal, err)

    def _show_job(
        self,
        job_id: str,
        summary: tuple[str, str, str, str] | None,
        detail: str,
        terminal: bool,
        err: str | None,
    ) -> None:
        """Render one job record (as ``Text``, never markup)."""
        info = self.query_one("#job-info", Static)
        value = self.query_one("#job-detail-value", Static)
        self._current_job_terminal = terminal
        if err or summary is None:
            info.update(Text(f"{job_id}: {err}", style="red"))
            value.update("")
            self._stop_follow()
            return
        status, target, age_text, progress = summary
        line = Text.assemble(
            (job_id, "bold"),
            "  ",
            (status, _STATUS_STYLES.get(status, "")),
            f" · {target} · {age_text} ago",
        )
        if progress:
            line.append(f"\nprogress: {progress}", style="dim")
        if self._following:
            line.append(
                f"  · following every {_JOB_POLL_SECONDS:g}s", style="dim italic"
            )
        if not terminal:
            line.append("  · x cancels", style="dim")
        info.update(line)
        value.update(Text(detail))
        # A job that reached a terminal state won't change again — stop polling
        # rather than hammer the connection for a record that is now frozen.
        if terminal:
            self._stop_follow()

    def action_toggle_follow(self) -> None:
        """Re-read the selected job every few seconds while it is still running."""
        if self.query_one("#main", ContentSwitcher).current != "job-pane":
            return
        if self._following:
            self._stop_follow()
            self.notify("stopped following")
            return
        if not self._current_job:
            self.notify("select a job first")
            return
        if self._current_job_terminal:
            self.notify("job has already finished — nothing to follow")
            return
        self._following = True
        self._follow_timer = self.set_interval(_JOB_POLL_SECONDS, self._poll_job)
        self._select_job(self._current_job)

    def _stop_follow(self) -> None:
        self._following = False
        if self._follow_timer is not None:
            self._follow_timer.stop()
            self._follow_timer = None

    def _poll_job(self) -> None:
        if not (self._following and self._current_job):
            return
        cfg, err = self._cfg()
        if err:
            # _show_job stops the follow, so a broken target can't keep polling.
            self._show_job(self._current_job, None, "", True, err)
            return
        self._load_job(
            cfg, self._current_job, self._epoch, self._job_tables.get(self._current_job)
        )

    def action_cancel_job(self) -> None:
        """Cancel the selected job, after a confirmation."""
        if self.query_one("#main", ContentSwitcher).current != "job-pane":
            return
        if not self._current_job:
            self.notify("select a job first")
            return
        if self._current_job_terminal:
            self.notify("job has already finished — nothing to cancel")
            return
        job_id = self._current_job
        self.push_screen(
            ConfirmAction(
                f"Cancel job {job_id}?",
                "The server stops the refresh; rows already written stay.",
                "Cancel job",
                "warning",
                cancel_label="Keep running",
            ),
            lambda ok: self._on_cancel_confirmed(job_id, ok),
        )

    def _on_cancel_confirmed(self, job_id: str, confirmed: bool | None) -> None:
        if not confirmed:
            return
        cfg, err = self._cfg()
        if err:
            self._job_cancelled(job_id, False, err)
            return
        self._pane("#job-info", Static).update(f"cancelling job {job_id}…")
        self._cancel_job(cfg, job_id, self._epoch)

    @work(thread=True, group="tools")
    def _cancel_job(self, cfg, job_id: str, epoch: int = 0) -> None:
        try:
            ok = bool(connect(cfg).cancel_job(job_id))
            err = None
        except Exception as exc:  # noqa: BLE001 - surface to the pane
            ok, err = False, f"{type(exc).__name__}: {exc}"
        self._post(epoch, self._job_cancelled, job_id, ok, err)

    def _job_cancelled(self, job_id: str, ok: bool, err: str | None) -> None:
        if err:
            self.notify(f"cancel {job_id}: {err}", severity="error")
        elif not ok:
            self.notify(f"the server did not cancel {job_id}", severity="warning")
        else:
            self.notify(f"cancelled {job_id}")
        self._stop_follow()
        if self._current_job == job_id:
            self._select_job(job_id)
        self._refresh_jobs()

    # --- functions viewer -------------------------------------------------

    def action_refresh_functions(self) -> None:
        self._refresh_functions()

    def _refresh_functions(self) -> None:
        """List the catalog's Function versions into the nav."""
        cfg, err = self._cfg()
        if err:
            self._set_functions([], err)
        else:
            self._list_functions(cfg, self._epoch)

    @work(thread=True, group="listing", exclusive=True)
    def _list_functions(self, cfg, epoch: int = 0) -> None:
        try:
            versions = sorted(
                newest_first(
                    list(
                        connect(cfg).list_functions(
                            namespace_path=cfg.namespace_path or None
                        )
                    )
                ),
                key=function_name,
            )
            # The detail text rides along so selecting a leaf needs no read.
            rows = [
                (
                    function_name(fv),
                    function_version(fv),
                    _function_label(fv),
                    format_function_detail(fv),
                )
                for fv in versions
            ]
            err = None
        except Exception as exc:  # noqa: BLE001 - surface to the tree
            rows, err = [], f"{type(exc).__name__}: {exc}"
        self._post(epoch, self._set_functions, rows, err)

    def _set_functions(
        self, rows: list[tuple[str, str, str, str]], err: str | None
    ) -> None:
        node = self._functions_node
        if node is None:
            return
        self._reset_section(
            node,
            "functions-refresh",
            f"Functions — {len(rows)}" if rows else "Functions",
        )
        if err:
            node.add_leaf(f"⚠ {err[:48]}", data=None)
        elif not rows:
            node.add_leaf("(no functions)", data=None)
        else:
            for name, version, label, detail in rows:
                node.add_leaf(label, data=("function", name, version, detail))
        node.expand()

    def _show_function(self, name: str, version: str, detail: str) -> None:
        self._current_function = (name, version)
        self._pane("#function-info", Static).update(
            Text.assemble((f"{name}@{version}", "bold"), "  · Drop version below")
        )
        self._pane("#function-detail-value", Static).update(Text(detail))

    @on(Button.Pressed, "#function-drop")
    def _on_function_drop(self, _event: Button.Pressed) -> None:
        if self._current_function is None:
            self.notify("select a Function version first")
            return
        name, version = self._current_function
        self.push_screen(
            ConfirmAction(
                f"Drop Function {name}@{version}?",
                "Tables bound to this version keep their columns but can no "
                "longer refresh them.",
                "Drop",
                "error",
            ),
            lambda ok: self._on_drop_confirmed(name, version, ok),
        )

    def _on_drop_confirmed(
        self, name: str, version: str, confirmed: bool | None
    ) -> None:
        if not confirmed:
            return
        cfg, err = self._cfg()
        if err:
            self._function_dropped(name, version, False, err)
            return
        self._pane("#function-info", Static).update(f"dropping {name}@{version}…")
        self._drop_function(cfg, name, version, self._epoch)

    @work(thread=True, group="tools")
    def _drop_function(self, cfg, name: str, version: str, epoch: int = 0) -> None:
        try:
            ok = bool(
                connect(cfg).drop_function(
                    name, version=version, namespace_path=cfg.namespace_path or None
                )
            )
            err = None
        except Exception as exc:  # noqa: BLE001 - surface to the pane
            ok, err = False, f"{type(exc).__name__}: {exc}"
        self._post(epoch, self._function_dropped, name, version, ok, err)

    def _function_dropped(
        self, name: str, version: str, ok: bool, err: str | None
    ) -> None:
        info = self._pane("#function-info", Static)
        if err:
            info.update(Text(f"{name}@{version}: {err}", style="red"))
            return
        if not ok:
            info.update(Text(f"{name}@{version} was not found", style="red"))
            return
        self.notify(f"dropped {name}@{version}")
        self._current_function = None
        info.update(_FUNCTION_PLACEHOLDER)
        self._pane("#function-detail-value", Static).update("")
        self._refresh_functions()

    # --- tools: delete table ----------------------------------------------

    def _pane(self, selector: str, kind):
        """Query the app's own screen, not whatever is on top of it.

        ``App.query_one`` resolves against the topmost screen, so every lookup
        into a pane would fail while a ``ConfirmAction`` is up — and a listing
        that lands from a worker mid-confirmation does exactly that.
        """
        return self.screen_stack[0].query_one(selector, kind)

    def _refresh_delete_tables(self) -> None:
        """List what the delete tool is allowed to drop on this database."""
        cfg, err = self._cfg()
        if err:
            self._set_delete_tables([], err)
        else:
            self._list_delete_tables(cfg, self._epoch)

    @work(thread=True, group="tools")
    def _list_delete_tables(self, cfg, epoch: int = 0) -> None:
        try:
            names = deletable_tables(list(connect(cfg).table_names()), cfg)
            err = None
        except Exception as exc:  # noqa: BLE001 - surface to the pane
            names, err = [], f"{type(exc).__name__}: {exc}"
        self._post(epoch, self._set_delete_tables, names, err)

    def _set_delete_tables(self, names: list[str], err: str | None) -> None:
        self._delete_names = list(names)
        info = self._pane("#delete-info", Static)
        options = self._pane("#delete-list", OptionList)
        options.clear_options()
        if err:
            info.update(Text(err, style="red"))
        elif not names:
            info.update("no deletable example tables on this database")
        else:
            info.update(
                f"{len(names)} example table(s) — pick one, or type its name below"
            )
            # Text prompts, so a bracket in a table name is not read as markup.
            options.add_options([Text(n) for n in names])

    @on(OptionList.OptionSelected, "#delete-list")
    def _on_delete_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Clicking a listed table fills the name box rather than deleting it."""
        if 0 <= event.option_index < len(self._delete_names):
            self._pane("#delete-name", Input).value = self._delete_names[
                event.option_index
            ]
            self._pane("#delete-status", Static).update("")

    @on(Input.Submitted, "#delete-name")
    def _on_delete_name_submitted(self, _event: Input.Submitted) -> None:
        self._request_delete()

    @on(Button.Pressed, "#delete-go")
    def _on_delete_pressed(self, _event: Button.Pressed) -> None:
        self._request_delete()

    def _request_delete(self) -> None:
        """Check the named table against the database, then raise the modal."""
        name = self._pane("#delete-name", Input).value.strip()
        status = self._pane("#delete-status", Static)
        if not name:
            status.update(Text("pick a table above, or type its name", "yellow"))
            return
        cfg, err = self._cfg()
        if err:
            status.update(Text(err, "red"))
            return
        if is_protected(name):
            # The shared tables are never ours to drop: a name-based rule, so
            # it needs no read to enforce.
            status.update(
                Text(f"{name} is a shared table — it can't be deleted", "red")
            )
            return
        if not name.startswith(cfg.table_prefix):
            status.update(
                Text(
                    f"{name} is not an example table (prefix {cfg.table_prefix!r}); "
                    "refusing to drop it",
                    "red",
                )
            )
            return
        status.update(f"checking {name}…")
        self._verify_target(cfg, name, self._epoch)

    @work(thread=True, group="tools")
    def _verify_target(self, cfg, name: str, epoch: int = 0) -> None:
        """Re-read the table list so the verdict describes the database *now*.

        The pane's listing is a snapshot from the last refresh; a table
        recreated since — by an ingest step in a terminal, or by this app's own
        runner — would be refused as "no such table" while the Tables section
        plainly lists it. So the check that gates a drop reads the database and
        the pane is repainted from the same read.
        """
        try:
            names = deletable_tables(list(connect(cfg).table_names()), cfg)
            err = None
        except Exception as exc:  # noqa: BLE001 - surface to the pane
            names, err = [], f"{type(exc).__name__}: {exc}"
        self._post(epoch, self._confirm_target, name, names, err)

    def _confirm_target(self, name: str, names: list[str], err: str | None) -> None:
        status = self._pane("#delete-status", Static)
        if err:
            status.update(Text(err, "red"))
            return
        # Repaint the list from the read that just decided this, so what the
        # pane offers and what it will accept can never disagree.
        self._set_delete_tables(names, None)
        self._pane("#delete-name", Input).value = name
        if name not in names:
            status.update(Text(f"no table named {name!r} on this database", "red"))
            return
        status.update("")
        self.push_screen(ConfirmDelete(name), lambda ok: self._on_confirmed(name, ok))

    def _on_confirmed(self, name: str, confirmed: bool | None) -> None:
        """Run the drop, once the modal comes back with a yes."""
        if not confirmed:
            return
        cfg, err = self._cfg()
        if err:
            self._table_deleted(name, err)
            return
        self._pane("#delete-status", Static).update(f"deleting {name}…")
        self._delete_table(cfg, name, self._epoch)

    @work(thread=True, group="tools")
    def _delete_table(self, cfg, name: str, epoch: int = 0) -> None:
        try:
            connect(cfg).drop_table(name)
            err = None
        except Exception as exc:  # noqa: BLE001 - surface to the pane
            err = f"{type(exc).__name__}: {exc}"
        self._post(epoch, self._table_deleted, name, err)

    def _table_deleted(self, name: str, err: str | None) -> None:
        status = self._pane("#delete-status", Static)
        if err:
            status.update(Text(f"{name}: {err}", "red"))
            return
        status.update(Text(f"dropped {name}", "green"))
        self._pane("#delete-name", Input).value = ""
        self.notify(f"dropped {name}")
        # The table is gone from every listing that named it — including the
        # viewer, if that is what it happened to be showing.
        if self._current_table == name:
            self._current_table = None
            self._table_cols, self._table_rows = [], []
            self.query_one("#table-info", Static).update(_TABLE_PLACEHOLDER)
            self.query_one("#table-view", DataTable).clear(columns=True)
            self.query_one("#cell-value", Static).update(_DETAIL_PLACEHOLDER)
        self._refresh_delete_tables()
        self._refresh_tables()

    # --- running ----------------------------------------------------------

    def write_log(self, message: str) -> None:
        """Queue a message for the log pane (safe from any thread)."""
        self._log_queue.put(message)

    def _drain_log(self) -> None:
        """Flush queued log lines to the RichLog (runs on the UI thread)."""
        try:
            log = self.query_one("#log", RichLog)
        except Exception:  # noqa: BLE001 - not mounted yet / tearing down
            return
        while True:
            try:
                log.write(self._log_queue.get_nowait())
            except queue.Empty:
                break

    def action_run(self) -> None:
        self._start_run()

    @on(Button.Pressed, "#run")
    def _on_run(self, _event: Button.Pressed) -> None:
        self._start_run()

    def _start_run(self) -> None:
        # In the browsing views the primary action re-queries what is on
        # screen rather than running a step. With nothing selected — the state
        # a retarget leaves behind — it re-lists the section instead.
        pane = self.query_one("#main", ContentSwitcher).current
        if pane == "job-pane":
            if self._current_job:
                self._select_job(self._current_job)
            else:
                self._refresh_jobs()
            return
        if pane == "table-pane":
            if self._current_table:
                self._open_table(self._current_table, "refreshing")
            else:
                self._refresh_tables()
            return
        if pane == "function-pane":
            self._refresh_functions()
            return
        if pane == "tool-pane":
            self._refresh_delete_tables()
            return
        if self._current_tool is not None:
            self._start_tool(self._current_tool)
            return
        if self._current is None:
            return
        example, step = self._current
        argv = self._build_argv(step)
        self.write_log(f"[b]▶ {example.name}:{step.key}[/b]")
        self._run_step(step, argv)

    def _start_tool(self, name: str) -> None:
        """Dispatch an ops tool from the run pane (Cleanup confirms first)."""
        if name == "cleanup":
            cfg, err = self._cfg()
            if err:
                self.write_log(f"[red]✗ cleanup: {err}[/red]")
                return
            self.push_screen(
                ConfirmAction(
                    f"Drop every example table with prefix {cfg.table_prefix!r} "
                    f"on {cfg.db_uri}?",
                    "This runs `cleanup --yes`; the shared fineweb_edu is never dropped.",
                    "Cleanup",
                    "error",
                ),
                lambda ok: ok and self._dispatch_tool("cleanup", ["--yes"]),
            )
            return
        self._dispatch_tool(name, [])

    def _dispatch_tool(self, name: str, extra_argv: list[str]) -> None:
        self.write_log(f"[b]▶ {name}[/b]")
        self._run_tool(name, extra_argv)

    def _common_argv(self) -> list[str]:
        """The connection controls as CLI arguments."""
        argv: list[str] = []
        config = self.query_one("#config", Input).value.strip()
        if config:
            argv += ["--config", config]
        db_uri = self._db_uri_override()
        if db_uri:
            argv += ["--db-uri", db_uri]
        argv += ["--log-level", str(self.query_one("#log_level", Select).value)]
        return argv

    def _build_argv(self, step: Step) -> list[str]:
        """Translate the form + global controls into the step CLI's arguments."""
        argv = self._common_argv()
        if step.gpu and self._gpu_select is not None:
            choice = self._gpu_select.value
            if choice == "gpu":
                argv.append("--gpu")
            elif choice == "no-gpu":
                argv.append("--no-gpu")
        for name, (param, widget) in self._fields.items():
            flag = "--" + name.replace("_", "-")
            if param.type is bool:
                argv.append(flag if widget.value else f"--no-{name.replace('_', '-')}")
            else:
                value = str(widget.value).strip()
                if value:  # blank means "use the step default"
                    argv += [flag, value]
        return argv

    def _run_step(self, step: Step, argv: list[str]) -> None:
        """Run a step's generated CLI (tests intercept this seam)."""
        self._run_command(
            step.key,
            step.key,
            "fe_examples.examples.cli",
            step.key.replace("-", "_"),
            argv,
        )

    def _run_tool(self, name: str, extra_argv: list[str]) -> None:
        """Run an ops CLI with the connection controls (tests intercept this seam)."""
        self._run_command(
            name,
            name,
            f"fe_examples.ops.{name.replace('-', '_')}",
            "app",
            [*extra_argv, *self._common_argv()],
        )

    @work(thread=True, group="runner", exclusive=True)
    def _run_command(
        self, label: str, script: str, module: str, attr: str, argv: list[str]
    ) -> None:
        """Run a console script in a subprocess, streaming its output to the log."""
        import os
        import subprocess
        import sys

        exe = Path(sys.executable).with_name(script)
        if exe.exists():
            cmd = [str(exe), *argv]
        else:  # fallback: invoke the click/typer command object directly
            cmd = [
                sys.executable,
                "-c",
                f"from {module} import {attr} as c; c()",
                *argv,
            ]
        self.write_log(f"[dim]$ {script} {' '.join(argv)}[/dim]")
        try:
            proc = subprocess.Popen(  # noqa: S603 - cmd is our own console script
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except Exception as exc:  # noqa: BLE001
            self.write_log(f"[red]✗ failed to launch {label}: {exc}[/red]")
            return
        for line in proc.stdout or []:
            self.write_log(line.rstrip("\n"))
        code = proc.wait()
        if code == 0:
            self.write_log(f"[green]✔ {label} finished[/green]")
        else:
            self.write_log(f"[red]✗ {label} exited with code {code}[/red]")


def main() -> None:
    """Console-script entry point for ``uv run tui``."""
    ExamplesTUI().run()


if __name__ == "__main__":
    main()

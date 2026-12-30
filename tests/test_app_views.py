"""Headless tests for the Streamlit pages (``streamlit.testing.v1.AppTest``).

Each page runs in a real Streamlit script runner. The database boundary is the
fake connection from ``tests/_fakes.py`` (patched into ``fe_examples.app.data``),
and the run registry gets a fake ``Popen`` so pressing **Run** records the
command instead of launching it.
"""

from __future__ import annotations

import io
import time
from types import SimpleNamespace
from typing import Any, ClassVar

import pyarrow as pa
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from fe_examples.app import data
from fe_examples.app.runner import Run, RunRegistry
from tests._fakes import (
    FakeConn,
    FakeFailure,
    FakeJob,
    FakeTable,
    fake_config,
    fake_function_version,
    function_version_from,
)
from tests.conftest import make_png

PREFIX = "fe_examples_"
_TIMEOUT = 30


class FakePopen:
    """Records the command; prints one line and exits with ``code``."""

    calls: ClassVar[list[list[str]]] = []
    code = 0

    def __init__(self, command, **_: Any) -> None:
        FakePopen.calls.append(list(command))
        self.stdout = io.StringIO("hello from the fake\n")
        self._code = FakePopen.code

    def wait(self) -> int:
        return self._code

    def terminate(self) -> None:  # pragma: no cover - only for a live run
        pass


def _page(target: str, example: str = "") -> None:
    """The AppTest script: import a page and render it."""
    import importlib

    from fe_examples.examples import get_example

    module, attr = target.split(":")
    render = getattr(importlib.import_module(module), attr)
    if example:
        render(get_example(example))
    else:
        render()


def _computed(
    name: str, kind: str, extra: dict[bytes, bytes] | None = None
) -> pa.Field:
    meta = {b"computed_column": b"true", b"computed_column.kind": kind.encode()}
    return pa.field(name, pa.int64(), metadata=meta | (extra or {}))


def _images_table() -> FakeTable:
    schema = pa.schema(
        [
            pa.field("image", pa.binary()),
            pa.field("image_id", pa.string()),
            pa.field("embedding", pa.list_(pa.float32(), 2)),
            _computed("width", "function"),
        ]
    )
    rows = [
        {
            "image": make_png(),
            "image_id": "cat_1",
            "embedding": [1.0, 0.0],
            "width": 64,
        },
        {
            "image": make_png((0, 0, 200)),
            "image_id": "dog_2",
            "embedding": [0.0, 1.0],
            "width": None,
        },
    ]
    return FakeTable(f"{PREFIX}images", rows, schema=schema, version=3)


@pytest.fixture
def env(monkeypatch):
    st.cache_data.clear()
    st.cache_resource.clear()
    FakePopen.calls = []
    FakePopen.code = 0
    conn = FakeConn(
        {
            f"{PREFIX}images": _images_table(),
            f"{PREFIX}products": FakeTable(
                f"{PREFIX}products",
                [{"product_id": "p1", "description": "warm\njacket"}],
            ),
            "fineweb_edu": FakeTable("fineweb_edu", [{"text": "shared"}]),
            "someone_else": FakeTable("someone_else", [{"x": 1}]),
        },
        jobs=[
            FakeJob(
                "job-ok",
                state="finished",
                spec={"column": "width"},
                creation_ms=int(time.time() * 1000) - 60_000,
            ),
            FakeJob(
                "job-run",
                state="running",
                creation_ms=int(time.time() * 1000) - 5_000,
            ),
            FakeJob(
                "job-sys",
                state="failed",
                job_type="billing_export",
                failure=FakeFailure(phase="execute", message="boom"),
                creation_ms=int(time.time() * 1000) - 120_000,
            ),
        ],
        job_tables={"job-ok": f"{PREFIX}images", "job-run": f"{PREFIX}images"},
        functions=[
            fake_function_version("text_stats", "1"),
            fake_function_version("text_stats", "2"),
            fake_function_version("image_info", "1"),
        ],
    )
    monkeypatch.setattr(
        data,
        "load_config",
        lambda path=None, *, db_uri_override=None, gpu_override=None: fake_config(
            db_uri=db_uri_override or "db://test"
        ),
    )
    monkeypatch.setattr(data, "connect", lambda cfg: conn)
    registry = RunRegistry(popen=FakePopen)
    monkeypatch.setattr(data, "registry", lambda: registry)
    yield SimpleNamespace(conn=conn, registry=registry)
    st.cache_data.clear()
    st.cache_resource.clear()


def _run(target: str, example: str = "", **state: Any) -> AppTest:
    at = AppTest.from_function(_page, args=(target, example), default_timeout=_TIMEOUT)
    for key, value in state.items():
        at.session_state[key] = value
    return at.run()


def _text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.value for e in at.error] + [i.value for i in at.info]
    parts += [c.value for c in at.code]
    return "\n".join(str(p) for p in parts)


def _select(key: str, row: int) -> dict:
    return {key: {"selection": {"rows": [row], "columns": [], "cells": []}}}


def _wait_runs(registry: RunRegistry) -> None:
    deadline = time.monotonic() + 10
    while registry.active() and time.monotonic() < deadline:
        time.sleep(0.01)


# --- tables -------------------------------------------------------------------


def test_tables_page_lists_and_reads_a_table(env):
    at = _run("fe_examples.app.views.tables:render")
    assert not at.exception
    box = at.selectbox(key="tables.selected")
    assert box.options == [
        f"{PREFIX}images",
        f"{PREFIX}products",
        "fineweb_edu (shared)",
    ]
    text = _text(at)
    assert f"**{PREFIX}images** — 2 rows × 4 cols (showing 2)" in text
    assert "v3 (3 versions)" in text
    assert "1 computed" in text
    # The grid marks the Function column.
    grid = at.dataframe[0].value
    assert list(grid.columns) == ["image", "image_id", "embedding", "ƒ width"]
    # Images become small JPEG thumbnails for the grid's image column.
    assert grid.iloc[0]["image"].startswith("data:image/jpeg;base64,")
    assert len(at.tabs) == 3  # Rows, Schema, Gallery: the PNG column is detected


def test_tables_where_filter_reaches_the_query(env):
    at = _run(
        "fe_examples.app.views.tables:render", **{"tables.where": "width IS NULL"}
    )
    assert not at.exception
    table = env.conn.tables[f"{PREFIX}images"]
    assert "width IS NULL" in table.wheres
    assert "width IS NULL" in table.counts
    assert "where `width IS NULL`" in _text(at)
    assert len(at.dataframe[0].value) == 1


def test_tables_row_detail_shows_media_and_finds_neighbours(env):
    key = f"tables.grid.{PREFIX}images.None.2"
    at = _run("fe_examples.app.views.tables:render", **_select(key, 0))
    assert not at.exception
    text = _text(at)
    assert "**Row** · cat_1" in text
    assert "2 floats · ‖v‖ 1.000" in text
    at.button(key="tables.near").click().run()
    assert not at.exception
    hits = next(d.value for d in at.dataframe if "_distance" in d.value.columns)
    assert list(hits["image_id"]) == ["cat_1", "dog_2"]


def test_tables_detail_renders_long_text(env):
    at = _run(
        "fe_examples.app.views.tables:render",
        **{"tables.selected": f"{PREFIX}products"},
        **_select(f"tables.grid.{PREFIX}products.None.1", 0),
    )
    assert not at.exception
    assert any(c.value == "warm\njacket" for c in at.code)


def test_tables_page_with_no_tables(env):
    env.conn.tables.clear()
    at = _run("fe_examples.app.views.tables:render")
    assert "No example tables" in _text(at)


def test_unusable_target_is_reported_not_raised(env, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("missing required config")

    monkeypatch.setattr(data, "load_config", boom)
    at = _run("fe_examples.app.views.tables:render")
    assert not at.exception
    assert "No usable database" in at.error[0].value
    assert "missing required config" in at.error[0].value


def test_a_failing_read_is_shown_on_the_page(env, monkeypatch):
    def broken(_cfg):
        raise ConnectionError("cluster unreachable")

    monkeypatch.setattr(data, "connect", broken)
    for page in ("tables", "jobs", "functions"):
        at = _run(f"fe_examples.app.views.{page}:render")
        assert not at.exception
        assert "ConnectionError: cluster unreachable" in at.error[0].value


# --- jobs -----------------------------------------------------------------------


def _jobs_grid(mine: bool = True) -> str:
    return f"jobs.grid.0..(all).{mine}.100"


def test_jobs_page_lists_example_jobs_newest_first(env):
    at = _run("fe_examples.app.views.jobs:render")
    assert not at.exception
    grid = at.dataframe[0].value
    assert list(grid["job id"]) == ["job-run", "job-ok"]
    assert "newest 3 jobs on `db://test`: 1 running, 1 finished, 1 failed." in _text(at)
    # Turning the filter off shows the cluster's own jobs too.
    at.toggle(key="jobs.mine").set_value(False).run()
    assert list(at.dataframe[0].value["job id"]) == ["job-run", "job-ok", "job-sys"]


def test_jobs_page_shows_a_record_and_cancels_after_confirming(env):
    at = _run("fe_examples.app.views.jobs:render", **_select(_jobs_grid(), 0))
    assert not at.exception
    detail = "\n".join(c.value for c in at.code)
    assert "job_id:   job-run" in detail
    assert "state:    running" in detail
    at.button(key="jobs.cancel.job-run").click().run()
    assert "Cancel job job-run?" in _text(at)
    assert env.conn.cancelled == []
    at.button(key="jobs.confirm.job-run.yes").click().run()
    assert env.conn.cancelled == ["job-run"]
    assert env.conn.jobs["job-run"].state() == "cancelled"


def test_jobs_keep_running_cancels_nothing(env):
    at = _run("fe_examples.app.views.jobs:render", **_select(_jobs_grid(), 0))
    at.button(key="jobs.cancel.job-run").click().run()
    at.button(key="jobs.confirm.job-run.no").click().run()
    assert env.conn.cancelled == []


def test_jobs_finished_job_has_no_cancel_and_failure_is_shown(env):
    at = _run(
        "fe_examples.app.views.jobs:render",
        **{"jobs.mine": False},
        **_select(_jobs_grid(mine=False), 2),
    )
    assert not at.exception
    assert not any(b.key == "jobs.cancel.job-sys" for b in at.button)
    detail = "\n".join(c.value for c in at.code)
    assert "failure:  phase=execute" in detail and "boom" in detail


def test_jobs_none_on_example_tables(env):
    for job in env.conn.jobs.values():
        env.conn.job_tables.pop(job.id(), None)
    at = _run("fe_examples.app.views.jobs:render")
    assert "None of the newest 3 jobs is on an example table" in _text(at)


def test_jobs_refresh_rereads(env):
    at = _run("fe_examples.app.views.jobs:render")
    env.conn.jobs["job-new"] = FakeJob(
        "job-new", state="running", creation_ms=int(time.time() * 1000)
    )
    env.conn.job_tables["job-new"] = f"{PREFIX}images"
    at.button(key="jobs.refresh").click().run()
    assert next(iter(at.dataframe[0].value["job id"])) == "job-new"


# --- functions --------------------------------------------------------------------


def test_functions_page_lists_and_drops_after_confirming(env):
    at = _run("fe_examples.app.views.functions:render")
    assert not at.exception
    grid = at.dataframe[0].value
    assert list(grid["name"]) == ["image_info", "text_stats", "text_stats"]
    assert "3 versions of 2 Functions in namespace `fe_examples`" in _text(at)

    at = _run(
        "fe_examples.app.views.functions:render",
        **_select("functions.grid.0.(all)", 0),
    )
    meta = dict(
        zip(at.table[0].value["Field"], at.table[0].value["Value"], strict=True)
    )
    assert meta["Name"] == "image_info"
    assert meta["Version"] == "1"
    assert list(at.table[1].value["Role"]) == ["input", "output"]
    # A hand-built version has no source digest: the source shows, unjudged.
    assert "no source digest to compare" in _text(at)
    assert at.code[0].language == "python"
    assert "def image_info(image: bytes) -> dict:" in at.code[0].value
    at.button(key="functions.drop.image_info.1").click().run()
    assert "Drop Function image_info@1?" in _text(at)
    at.button(key="functions.confirm.image_info.1.yes").click().run()
    assert env.conn.dropped_functions == [("image_info", "1")]
    assert list(at.dataframe[0].value["name"]) == ["text_stats", "text_stats"]


def test_functions_source_matches_a_version_registered_from_this_repo(env):
    from fe_examples.examples.images.imageinfo import build_image_info_udf

    udf = build_image_info_udf(fake_config(db_uri="db://test"))
    env.conn.functions = [
        function_version_from(udf, version="2", namespace_path=("fe_examples",))
    ]
    at = _run(
        "fe_examples.app.views.functions:render",
        **_select("functions.grid.0.(all)", 0),
    )
    assert not at.exception
    text = _text(at)
    assert "matches this version" in text
    assert "`fe_examples/examples/images/imageinfo.py`" in text
    assert "def image_info(image: bytes) -> dict:" in at.code[0].value


def test_functions_source_differs_or_is_missing(env):
    from fe_examples.examples.images.imageinfo import build_image_info_udf

    udf = build_image_info_udf(fake_config(db_uri="db://test"))
    old = function_version_from(udf, version="1", namespace_path=("fe_examples",))
    old = old.model_copy(update={"source_digest": "sha256:" + "0" * 64})
    env.conn.functions = [old, fake_function_version("mystery", "1")]
    at = _run(
        "fe_examples.app.views.functions:render",
        **_select("functions.grid.0.(all)", 0),
    )
    assert "differs from this version" in _text(at)
    assert "This version used different source" in _text(at)
    at = _run(
        "fe_examples.app.views.functions:render",
        **_select("functions.grid.0.(all)", 1),
    )
    assert "This repo has no Function named `mystery`" in _text(at)
    assert not at.code


def test_functions_filter_by_name(env):
    at = _run(
        "fe_examples.app.views.functions:render", **{"functions.name": "text_stats"}
    )
    assert list(at.dataframe[0].value["version"]) == ["2", "1"]


def test_functions_empty_catalog(env):
    env.conn.functions = []
    at = _run("fe_examples.app.views.functions:render")
    assert "No Functions registered yet" in _text(at)


# --- example pages -----------------------------------------------------------------


def test_example_page_renders_status_steps_and_forms(env):
    at = _run("fe_examples.app.views.example:render", "images")
    assert not at.exception
    assert at.title[0].value == "Images"
    assert [t.label for t in at.tabs][:4] == [
        "1 - Ingest images",
        "2 - Image info",
        "3 - Embed",
        "4 - Caption",
    ]
    text = _text(at)
    assert "Image metadata, embeddings and captions · 4 steps" in text
    # Requirements name the step by number and label, not its CLI name.
    assert "Run step 1 (Ingest images) first." in text
    assert "Command line: `uv run embed`" in text
    status = at.dataframe[0].value
    assert list(status["table"]) == ["images"]
    assert status.iloc[0]["rows"] == "2"
    assert status.iloc[0]["filled"] == 0.5
    # Form fields come from the Param spec, keyed per example and step.
    assert at.number_input(key="images.ingest-images.num_images").value == 75
    assert at.checkbox(key="images.embed.search_demo").value is True
    assert at.text_input(key="images.embed.query_text").value == ""


def test_example_page_run_launches_the_step_cli(env):
    at = _run("fe_examples.app.views.example:render", "images")
    at.number_input(key="images.ingest-images.num_images").set_value(10)
    submit = next(
        b for b in at.button if b.proto.form_id.endswith("images.ingest-images")
    )
    submit.click().run()
    assert not at.exception
    assert len(FakePopen.calls) == 1
    command = FakePopen.calls[0]
    assert (
        "--num-images" in command and command[command.index("--num-images") + 1] == "10"
    )
    assert "--log-level" in command
    run = env.registry.latest("step:images:ingest-images")
    assert run is not None and run.display.startswith("uv run ingest-images ")
    _wait_runs(env.registry)
    at.run()
    assert "hello from the fake" in "\n".join(c.value for c in at.code)


def test_example_page_gpu_choice_reaches_the_argv(env):
    at = _run(
        "fe_examples.app.views.example:render",
        "images",
        **{"images.embed.gpu": "no-gpu"},
    )
    submit = next(b for b in at.button if b.proto.form_id.endswith("images.embed"))
    submit.click().run()
    assert "--no-gpu" in FakePopen.calls[0]


def test_example_page_without_tables(env):
    at = _run("fe_examples.app.views.example:render", "video")
    assert not at.exception
    assert "None of this example's tables exist yet" in _text(at)
    assert at.dataframe[0].value.iloc[0]["computed column"] == "(not created yet)"


def test_example_page_marks_views(env):
    # A view's columns come from its SELECT: no ƒ columns are coming.
    env.conn.tables[f"{PREFIX}videos"] = FakeTable(f"{PREFIX}videos", [{"id": 1}])
    env.conn.tables[f"{PREFIX}video_clips"] = FakeTable(
        f"{PREFIX}video_clips", [{"clip_id": 1}]
    )
    at = _run("fe_examples.app.views.example:render", "video")
    assert not at.exception
    status = at.dataframe[0].value.set_index("table")["computed column"]
    assert status["videos"] == "(none yet)"
    assert status["video_clips"] == "(view)"


def test_every_example_page_renders(env):
    from fe_examples.examples import all_examples

    for ex in all_examples():
        at = _run("fe_examples.app.views.example:render", ex.name)
        assert not at.exception, ex.name


# --- tools and runs ------------------------------------------------------------------


def test_stats_summarizes_every_example_table(env):
    at = _run("fe_examples.app.views.stats:render")
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Tables"] == "2"
    assert metrics["Rows"] == "3"
    assert metrics["Computed columns"] == "1"
    assert metrics["Filled"] == "50%"  # images.width: 1 of 2 rows
    grid = at.dataframe[0].value
    assert list(grid["table"]) == ["images", "products"]
    assert list(grid["state"]) == ["filling", "no ƒ columns"]
    assert next(iter(grid["filled"])) == 0.5
    assert "Select a table" in _text(at)


def test_stats_shared_tables_join_on_request(env):
    at = _run("fe_examples.app.views.stats:render", **{"stats.shared": True})
    assert list(at.dataframe[0].value["table"]) == [
        "images",
        "products",
        "fineweb_edu (shared)",
    ]


def test_stats_table_detail(env):
    at = _run(
        "fe_examples.app.views.stats:render",
        **_select("stats.grid.0.False", 0),
    )
    assert not at.exception
    assert at.subheader[0].value == f"{PREFIX}images"
    assert any(
        "ƒ width" in p.proto.text and "1/2" in p.proto.text for p in at.get("progress")
    )
    schema = at.table[0].value
    assert "ƒ width" in list(schema["column"])
    vectors = at.table[1].value
    assert list(vectors["column"]) == ["embedding"]
    assert list(vectors["dim"]) == [2]
    sample = at.dataframe[1].value
    assert list(sample["image_id"]) == ["cat_1", "dog_2"]
    assert "Blob columns not read" not in _text(at)


def test_stats_with_no_example_tables(env):
    env.conn.tables = {"someone_else": FakeTable("someone_else", [{"x": 1}])}
    at = _run("fe_examples.app.views.stats:render")
    assert "No example tables (prefix `fe_examples_`)" in _text(at)


def test_stats_runs_the_ops_cli(env):
    at = _run("fe_examples.app.views.stats:render")
    at.checkbox[0].check()
    next(b for b in at.button if b.proto.form_id == "stats.form").click().run()
    command = FakePopen.calls[0]
    assert command[command.index("--sample") + 1] == "5"
    assert "--all-tables" in command
    assert env.registry.latest("tool:stats") is not None


def test_cleanup_dry_run_and_confirmed_cleanup(env):
    at = _run("fe_examples.app.views.tools:cleanup")
    at.checkbox(key="cleanup.functions").check().run()
    next(b for b in at.button if b.label == "Dry run").click().run()
    assert "--dry-run" in FakePopen.calls[0] and "--functions" in FakePopen.calls[0]
    _wait_runs(env.registry)

    at.run()
    next(b for b in at.button if b.label == "Cleanup").click().run()
    text = _text(at)
    assert "Drop 2 example tables on db://test?" in text
    assert f"{PREFIX}images, {PREFIX}products" in text
    assert len(FakePopen.calls) == 1  # nothing until the dialog says yes
    at.button(key="cleanup.confirm.yes").click().run()
    assert "--yes" in FakePopen.calls[1]


def test_delete_table_refuses_a_listed_name_it_may_not_drop(env, monkeypatch):
    # The page checks the picked name before the dialog. AppTest cannot type a
    # new option, so the listing offers the names to refuse.
    monkeypatch.setattr(
        data,
        "deletable",
        lambda key: [f"{PREFIX}images", "fineweb_edu", "someone_else"],
    )
    at = _run("fe_examples.app.views.tools:delete_table")
    for name, why in (
        ("fineweb_edu", "shared table"),
        ("someone_else", "not an example table"),
    ):
        at.selectbox(key="delete.pick.0").select(name).run()
        next(b for b in at.button if b.label == "Delete").click().run()
        assert why in _text(at)
        assert "Are you sure" not in _text(at)
    assert env.conn.dropped == []


def test_delete_table_refuses_names_it_may_not_drop():
    # Typed names reach this check. AppTest cannot type a new option into a
    # selectbox, so the check is exercised directly.
    from fe_examples.app.views.tools import _refusal

    names = [f"{PREFIX}images", f"{PREFIX}products"]
    for name, why in (
        ("fineweb_edu", "shared table"),
        ("someone_else", "not an example table"),
        (f"{PREFIX}nope", "No table named"),
    ):
        assert why in (_refusal(name, PREFIX, names) or "")
    assert _refusal(f"{PREFIX}images", PREFIX, names) is None


def test_delete_table_drops_after_confirming(env):
    at = _run("fe_examples.app.views.tools:delete_table")
    assert at.selectbox[0].options == [f"{PREFIX}images", f"{PREFIX}products"]
    at.selectbox(key="delete.pick.0").select(f"{PREFIX}products").run()
    next(b for b in at.button if b.label == "Delete").click().run()
    assert f"Are you sure you want to delete {PREFIX}products?" in _text(at)
    at.button(key=f"delete.confirm.{PREFIX}products.yes").click().run()
    assert env.conn.dropped == [f"{PREFIX}products"]
    assert at.selectbox[0].options == [f"{PREFIX}images"]


def test_runs_page_lists_runs_and_clears_finished(env):
    at = _run("fe_examples.app.views.runs:render")
    assert "Nothing run yet" in _text(at)
    env.registry.start("Stats", "tool:stats", ["stats"], "uv run stats")
    _wait_runs(env.registry)
    at.run()
    assert list(at.dataframe[0].value["run"]) == ["Stats"]
    assert "**Stats** · run #1" in _text(at)
    at.button(key="runs.clear").click().run()
    assert env.registry.runs() == []


# --- the app shell ---------------------------------------------------------------------


def test_main_renders_the_overview_and_sidebar(env):
    at = AppTest.from_file("../fe_examples/app/main.py", default_timeout=_TIMEOUT).run()
    assert not at.exception
    assert at.title[0].value == "LanceDB Functions"
    text = _text(at)
    assert "`db://test` · table prefix `fe_examples_`" in text  # the sidebar
    assert "1 of 1 tables created" in text  # images
    assert "1. Ingest images\n2. Image info" in text
    # Examples are grouped into sections, under their short names.
    assert [h.value for h in at.main.subheader] == ["Text", "Media"]
    assert "Debugging" not in text
    assert "#### Product search" in text
    assert at.sidebar.text_input(key=data.CONFIG_KEY) is not None
    at.sidebar.button[0].click().run()  # Reconnect
    assert not at.exception


def test_main_shows_flashes_and_active_runs(env):
    at = AppTest.from_file("../fe_examples/app/main.py", default_timeout=_TIMEOUT)
    at.session_state["app.flash"] = [("success", "dropped x", 0.0)]
    # A run that is still going, as far as the sidebar can tell.
    env.registry._runs.insert(
        0, Run(id=7, label="long", key="tool:stats", command=[], display="")
    )
    at.run()
    assert not at.exception
    assert any(s.value == "dropped x" for s in at.success)
    assert any("1 run in progress" in i.value for i in at.sidebar.info)

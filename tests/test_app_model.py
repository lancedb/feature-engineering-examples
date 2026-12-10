"""Pure helpers behind the Streamlit app (no Streamlit runtime needed)."""

from __future__ import annotations

import pyarrow as pa

from fe_examples.app import launch
from fe_examples.app.model import (
    EXAMPLE_NAV,
    HIDDEN_EXAMPLES,
    OTHER_SECTION,
    SECTIONS,
    audio_columns,
    build_argv,
    caption_for,
    column_header,
    common_argv,
    default_columns,
    detail_text,
    display_rows,
    example_sections,
    example_table_names,
    fill_groups,
    group_label,
    image_columns,
    initial_text,
    is_blob_field,
    looks_like_image,
    nav_entry,
    schema_rows,
    shell_line,
    step_run_key,
    step_tab_label,
    tool_run_key,
    vector_columns,
    vector_summary,
)
from fe_examples.core.spec import Example, Param, Step
from fe_examples.core.tables import ComputedColumn
from fe_examples.examples import get_example
from tests.conftest import make_png


def _step(gpu: bool = False) -> Step:
    return Step(
        key="demo-step",
        title="Demo",
        description="d",
        run=lambda cfg, **kw: None,
        params=(
            Param("table_name", str, "demo", "t"),
            Param("rows", int, 10, "n"),
            Param("ratio", float, 0.5, "r"),
            Param("overwrite", bool, True, "o"),
            Param("query_text", str, "", "q"),
        ),
        gpu=gpu,
    )


def test_common_argv_skips_blank_controls():
    assert common_argv() == []
    assert common_argv(" c.yaml ", "db://x", "DEBUG") == [
        "--config",
        "c.yaml",
        "--db-uri",
        "db://x",
        "--log-level",
        "DEBUG",
    ]


def test_build_argv_matches_the_cli_options():
    argv = build_argv(
        _step(),
        {
            "table_name": "pets",
            "rows": 25,
            "ratio": 1.5,
            "overwrite": False,
            "query_text": "  ",
        },
        common=["--log-level", "INFO"],
    )
    assert argv == [
        "--log-level",
        "INFO",
        "--table-name",
        "pets",
        "--rows",
        "25",
        "--ratio",
        "1.5",
        "--no-overwrite",
    ]


def test_build_argv_gpu_choice_only_on_gpu_steps():
    assert build_argv(_step(gpu=True), {}, gpu="gpu") == ["--gpu"]
    assert build_argv(_step(gpu=True), {}, gpu="no-gpu") == ["--no-gpu"]
    assert build_argv(_step(gpu=True), {}, gpu="default") == []
    assert build_argv(_step(gpu=False), {}, gpu="gpu") == []
    # A true bool is the positive flag; an omitted param is left to the CLI.
    assert build_argv(_step(), {"overwrite": True, "rows": None}) == ["--overwrite"]


def test_argv_round_trips_through_the_generated_click_command():
    from fe_examples.core.spec import build_command

    ex = get_example("images")
    step = ex.step("embed")
    values = {p.name: p.default for p in step.params} | {
        "query_text": "a cat",
        "search_demo": False,
    }
    cmd = build_command(ex, step)
    ctx = cmd.make_context(step.key, build_argv(step, values))
    assert ctx.params["query_text"] == "a cat"
    assert ctx.params["search_demo"] is False
    assert ctx.params["dim"] == 0


def test_shell_line_quotes_arguments():
    assert shell_line("stats", ["--where", "a = 'b'"]) == (
        "uv run stats --where 'a = '\"'\"'b'\"'\"''"
    )


def test_run_keys():
    ex = get_example("images")
    assert step_run_key(ex, ex.steps[0]) == "step:images:ingest-images"
    assert tool_run_key("stats") == "tool:stats"


def test_initial_text_shows_the_default_or_nothing():
    assert initial_text(Param("n", int, 5, "h")) == "5"
    assert initial_text(Param("g", float, None, "h")) == ""
    assert initial_text(Param("s", str, "", "h")) == ""


def test_example_table_names_follow_the_steps_tables():
    assert example_table_names(get_example("images"), "p_") == ["p_images"]
    assert example_table_names(get_example("audio"), "p_") == ["p_audio", "p_audio_wav"]
    assert example_table_names(get_example("video"), "p_") == [
        "p_videos",
        "p_video_clips",
        "p_video_frames",
    ]
    openai = example_table_names(get_example("openai"), "fe_")
    assert openai[:2] == ["fe_openai_probe", "fe_fineweb_sample"]
    assert "fe_openai_bulk_embed" in openai
    # A step with no tables contributes nothing.
    empty = Example("e", "E", "d", "text", steps=(Step("k", "t", "d", run=print),))
    assert example_table_names(empty, "p_") == []


def test_blob_and_vector_columns():
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field(
                "video", pa.large_binary(), metadata={b"lance-encoding:blob": b"true"}
            ),
            pa.field("embedding", pa.list_(pa.float32(), 4)),
            pa.field("audio", pa.list_(pa.float32())),
            pa.field("tags", pa.list_(pa.string())),
        ]
    )
    assert is_blob_field(schema.field("video"))
    assert not is_blob_field(schema.field("id"))
    assert default_columns(schema) == ["id", "embedding", "audio", "tags"]
    assert vector_columns(schema) == ["embedding"]


def test_media_detection():
    png = make_png()
    assert looks_like_image(png)
    assert looks_like_image(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
    assert not looks_like_image(b"%PDF-1.7")
    assert not looks_like_image("not bytes")
    rows = [{"image": None, "pdf": b"%PDF"}, {"image": png, "pdf": b"%PDF"}]
    assert image_columns(["image", "pdf", "missing"], rows) == ["image"]

    schema = pa.schema(
        [
            pa.field("audio", pa.list_(pa.float32())),
            pa.field("short", pa.list_(pa.float32())),
            pa.field("vec", pa.list_(pa.float32(), 2000)),
        ]
    )
    wave = [0.0] * 16000
    rows = [{"audio": wave, "short": [0.1, 0.2], "vec": wave[:2000]}]
    assert audio_columns(schema, ["audio", "short", "vec", "absent"], rows) == ["audio"]


def test_display_helpers():
    computed = {"score": ComputedColumn("score", "sql", expression="a + 1")}
    assert column_header("score", computed) == "ƒ score"
    assert column_header("a", computed) == "a"
    rows = display_rows(
        [{"a": b"xyz", "score": 1.23456, "v": list(range(20))}],
        ["a", "score", "v"],
        computed,
    )
    assert rows == [{"a": "<3 B>", "ƒ score": "1.235", "v": "[20 floats]"}]
    assert detail_text(None) == "(null)"
    assert detail_text(b"ab") == "<2 bytes>"
    assert detail_text("line1\nline2") == "line1\nline2"
    assert vector_summary([3.0, 4.0]) == "2 floats · ‖v‖ 5.000 · min 3 · max 4"
    assert vector_summary([]) == "0 floats"
    row = {"image_id": "cat_1", "label": 3, "caption": None}
    assert caption_for(row, ["image_id", "label", "caption"]) == "cat_1 · 3"
    assert caption_for({}, []) == ""


def test_schema_rows_and_fill_groups():
    schema = pa.schema(
        [
            pa.field("text", pa.string()),
            pa.field("n", pa.int64()),
            pa.field("w", pa.int64()),
            pa.field("s", pa.int64()),
            pa.field("x", pa.int64()),
        ]
    )
    computed = {
        "n": ComputedColumn("n", "sql", expression="length(text)"),
        "w": ComputedColumn("w", "function", function_ref="text_stats@1"),
        "s": ComputedColumn("s", "function", function_ref="text_stats@1"),
        "x": ComputedColumn("x", "function"),
    }
    rows = schema_rows(schema, computed)
    assert [(r.column, r.computed, r.source) for r in rows] == [
        ("text", "", ""),
        ("n", "sql", "length(text)"),
        ("w", "function", "text_stats@1"),
        ("s", "function", "text_stats@1"),
        ("x", "function", "?"),
    ]
    groups = fill_groups(schema.names, computed)
    assert [g[0] for g in groups] == [["n"], ["w", "s"], ["x"]]
    assert group_label(["a", "b"]) == "a, b"
    assert group_label(["a", "b", "c", "d", "e"]) == "a, b, c +2 more"


def test_launch_argv_disables_usage_stats_unless_asked():
    argv = launch.argv(["--server.port", "8502"])
    assert argv[:2] == ["streamlit", "run"]
    assert argv[-1].endswith("fe_examples/app/main.py")
    assert "--browser.gatherUsageStats=false" in argv
    assert "--server.port" in argv
    kept = launch.argv(["--browser.gatherUsageStats=true"])
    assert kept.count("--browser.gatherUsageStats=true") == 1
    assert "--browser.gatherUsageStats=false" not in kept


def test_launch_main_runs_streamlit(monkeypatch):
    import sys

    from streamlit.web import cli as stcli

    seen = {}
    monkeypatch.setattr(
        stcli, "main", lambda: seen.setdefault("argv", list(sys.argv)) and 0
    )
    monkeypatch.setattr(sys, "argv", ["app", "--server.port=9"])
    try:
        launch.main()
    except SystemExit as exc:
        assert exc.code in (0, None)
    assert seen["argv"][:3] == ["streamlit", "run", "--server.port=9"]


def test_every_registered_example_has_a_nav_entry():
    from fe_examples.examples import all_examples

    names = {ex.name for ex in all_examples()}
    # Each registered example is either in the menu or deliberately hidden.
    assert names == set(EXAMPLE_NAV) | HIDDEN_EXAMPLES
    assert not set(EXAMPLE_NAV) & HIDDEN_EXAMPLES
    assert {e.section for e in EXAMPLE_NAV.values()} == set(SECTIONS)
    urls = [e.url for e in EXAMPLE_NAV.values()]
    assert len(urls) == len(set(urls))
    labels = [e.label for e in EXAMPLE_NAV.values()]
    assert len(labels) == len(set(labels))


def test_example_sections_group_in_menu_order():
    from fe_examples.examples import all_examples

    sections = example_sections(all_examples())
    assert [(s, [e.label for _, e in m]) for s, m in sections] == [
        ("Text", ["FineWeb-Edu", "Product search", "OpenAI"]),
        ("Media", ["Images", "PDFs", "Audio", "Video"]),
    ]


def test_an_unlisted_example_still_gets_a_page():
    new = Example("new", "A brand new example", "d", "text")
    entry = nav_entry(new)
    assert (entry.section, entry.label, entry.url) == (
        OTHER_SECTION,
        "A brand new example",
        "new",
    )
    sections = example_sections([new, get_example("images")])
    assert [s for s, _ in sections] == ["Media", OTHER_SECTION]


def test_step_tab_label_is_the_cli_name():
    ex = get_example("openai")
    assert step_tab_label(1, ex.steps[0]) == "1 · openai-setup"


def test_fill_fraction_and_state():
    from types import SimpleNamespace as G

    from fe_examples.app.model import fill_fraction, fill_state, vector_norms

    assert fill_fraction(10, [G(filled=10), G(filled=5)]) == 0.75
    assert fill_fraction(10, [G(filled=None)]) is None
    assert fill_fraction(0, [G(filled=0)]) is None
    assert fill_state(0, []) == "empty"
    assert fill_state(3, []) == "no ƒ columns"
    assert fill_state(3, [G(filled=3)]) == "filled"
    assert fill_state(3, [G(filled=1)]) == "filling"
    assert fill_state(3, [G(filled=None)]) == "unknown"

    norms = vector_norms([{"v": [3.0, 4.0]}, {"v": None}, {"v": [0.0, 1.0]}], "v")
    assert norms == {
        "column": "v",
        "dim": 2,
        "sampled": 2,
        "‖v‖ min": 1.0,
        "‖v‖ avg": 3.0,
        "‖v‖ max": 5.0,
    }
    assert vector_norms([{"v": None}], "v")["dim"] is None

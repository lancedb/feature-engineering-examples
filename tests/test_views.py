"""SQL generation and catalog version selection for Function views."""

from __future__ import annotations

import pytest

from fe_examples.core import views


def test_quote_identifier_only_quotes_what_needs_it() -> None:
    assert views.quote_identifier("video_clips") == "video_clips"
    assert views.quote_identifier("clips2") == "clips2"
    assert views.quote_identifier("VideoClips") == "`VideoClips`"
    assert views.quote_identifier("has space") == "`has space`"
    assert views.quote_identifier("ti`ck") == "`ti``ck`"


def test_qualified_function_dots_the_namespace_path() -> None:
    # The dot is a path separator in SQL, not part of the name -- which is why
    # the catalog refuses one inside a name.
    assert views.qualified_function("video_clips", ["fe_examples"]) == (
        "fe_examples.video_clips"
    )
    assert views.qualified_function("video_clips", []) == "video_clips"
    assert views.qualified_function("video_clips") == "video_clips"
    assert views.qualified_function("Odd Name", ["ns"]) == "ns.`Odd Name`"


def test_expanded_view_sql_puts_the_function_in_from_position() -> None:
    sql = views.expanded_view_sql(
        view_name="fe_examples_video_clips",
        source_table="fe_examples_videos",
        function_name="fe_examples.video_clips",
        arguments=["video"],
        alias="clip",
        select=["video_id", "clip.chunk_id", "clip.frame"],
    )
    assert sql == (
        "CREATE MATERIALIZED VIEW fe_examples_video_clips AS "
        "SELECT video_id, clip.chunk_id, clip.frame "
        "FROM fe_examples_videos, UNNEST(fe_examples.video_clips(video)) AS expanded(clip)"
    )


def test_expanded_view_sql_select_star_where_and_limit() -> None:
    sql = views.expanded_view_sql(
        view_name="v",
        source_table="t",
        function_name="fn",
        arguments=["a", "b"],
        alias="x",
        where="a IS NOT NULL",
        limit=10,
        materialized=False,
    )
    assert sql == (
        "CREATE VIEW v AS SELECT * FROM t, UNNEST(fn(a, b)) AS expanded(x) "
        "WHERE a IS NOT NULL LIMIT 10"
    )


def test_expanded_view_sql_rejects_a_missing_alias_or_arguments() -> None:
    with pytest.raises(ValueError, match="at least one argument"):
        views.expanded_view_sql(
            view_name="v",
            source_table="t",
            function_name="fn",
            arguments=[],
            alias="x",
        )
    with pytest.raises(ValueError, match="needs an alias"):
        views.expanded_view_sql(
            view_name="v",
            source_table="t",
            function_name="fn",
            arguments=["a"],
            alias="",
        )


def test_function_view_sql_calls_the_function_in_select() -> None:
    sql = views.function_view_sql(
        view_name="fe_examples_video_frames",
        source_table="fe_examples_video_clips",
        function_name="fe_examples.clip_image_embedding",
        arguments=["frame"],
        output="frame_embedding",
        select=["video_id", "chunk_id"],
    )
    assert sql == (
        "CREATE MATERIALIZED VIEW fe_examples_video_frames AS "
        "SELECT video_id, chunk_id, "
        "fe_examples.clip_image_embedding(frame) AS frame_embedding "
        "FROM fe_examples_video_clips"
    )
    plain = views.function_view_sql(
        view_name="v",
        source_table="t",
        function_name="f",
        arguments=["Image Col"],
        output="out",
        where="x > 1",
        limit=3,
        materialized=False,
    )
    assert (
        plain
        == "CREATE VIEW v AS SELECT f(`Image Col`) AS out FROM t WHERE x > 1 LIMIT 3"
    )
    with pytest.raises(ValueError, match="argument"):
        views.function_view_sql(
            view_name="v", source_table="t", function_name="f", arguments=[], output="o"
        )
    with pytest.raises(ValueError, match="output"):
        views.function_view_sql(
            view_name="v",
            source_table="t",
            function_name="f",
            arguments=["a"],
            output="",
        )


@pytest.mark.parametrize(
    "message",
    [
        "materialized views are supported only on local databases",
        "CREATE MATERIALIZED VIEW is not supported here",
        "syntax error at or near MATERIALIZED",
    ],
)
def test_is_materialized_refusal_recognizes_the_server_messages(message: str) -> None:
    assert views.is_materialized_refusal(RuntimeError(message))


@pytest.mark.parametrize(
    "message",
    [
        "connection reset",
        # Failed while filling: falling back would hide it behind a plain view.
        "materialized view fe_examples_video_clips failed: Function error",
        "unsupported codec in clip 3",
    ],
)
def test_is_materialized_refusal_leaves_other_errors_alone(message: str) -> None:
    assert not views.is_materialized_refusal(RuntimeError(message))


def test_view_outcome_summary_reports_the_fan_out() -> None:
    outcome = views.ViewOutcome(
        view_name="v",
        materialized=True,
        rows=40,
        source_rows=4,
        sql="",
        elapsed_s=1.25,
    )
    assert outcome.summary() == "v: materialized view, 4 -> 40 rows in 1.2s"

    plain = views.ViewOutcome(
        view_name="v", materialized=False, rows=3, source_rows=0, sql="", elapsed_s=0.5
    )
    assert plain.summary() == "v: view, 3 rows in 0.5s"


# --- create_expanded_view (end to end against the fakes) ---------------------


def _rows(n: int) -> list[dict]:
    return [{"video_id": f"v{i}", "video": b"\x00"} for i in range(n)]


def _udf(cfg):
    from fe_examples.examples.video.clips import build_video_clips_udf

    return build_video_clips_udf(cfg)


def test_create_expanded_view_registers_then_issues_the_ddl() -> None:
    from tests._fakes import FakeConn, FakeTable, fake_config

    cfg = fake_config()
    conn = FakeConn({"fe_examples_videos": FakeTable("fe_examples_videos", _rows(4))})
    out = views.create_expanded_view(
        conn=conn,
        cfg=cfg,
        view_name="fe_examples_video_clips",
        source_table="fe_examples_videos",
        udf_def=_udf(cfg),
        arguments=["video"],
        alias="clip",
        select=["video_id", "clip.chunk_id"],
    )
    assert conn.registered, "the chunker Function must be registered first"
    assert conn.queries == [
        "CREATE MATERIALIZED VIEW fe_examples_video_clips AS "
        "SELECT video_id, clip.chunk_id "
        "FROM fe_examples_videos, UNNEST(fe_examples.video_clips@1(video)) AS expanded(clip)"
    ]
    assert conn.drained == conn.queries  # read to the end, so the view is complete
    assert out.materialized is True
    assert out.source_rows == 4
    assert "materialized view" in out.summary()


def test_expanded_view_uses_the_matching_version_even_when_older() -> None:
    from fe_examples.examples.video.clips import build_video_clips_udf
    from tests._fakes import FakeConn, FakeTable, entry_with_runtime, fake_config

    cfg = fake_config()
    conn = FakeConn({"videos": FakeTable("videos", _rows(1))})
    older = build_video_clips_udf(cfg, max_clips=1)
    latest = build_video_clips_udf(cfg, max_clips=2)
    for version, definition in [("4", older), ("5", latest)]:
        entry = entry_with_runtime(definition, version=version)
        entry.namespace_path = tuple(cfg.namespace_path)
        conn.functions.append(entry)

    out = views.create_expanded_view(
        conn=conn,
        cfg=cfg,
        view_name="clips",
        source_table="videos",
        udf_def=older,
        arguments=["video"],
        alias="clip",
        select=["video_id", "clip.chunk_id"],
    )
    assert not conn.registered
    assert "UNNEST(fe_examples.video_clips@4(video)) AS expanded(clip)" in out.sql


def test_create_expanded_view_surfaces_an_error_while_filling() -> None:
    from tests._fakes import FakeConn, FakeTable, fake_config

    cfg = fake_config()
    conn = FakeConn({"fe_examples_videos": FakeTable("fe_examples_videos", _rows(2))})
    conn.sql_read_error = RuntimeError(
        "materialized view fe_examples_video_clips failed: Function error"
    )
    with pytest.raises(RuntimeError, match="Function error"):
        views.create_expanded_view(
            conn=conn,
            cfg=cfg,
            view_name="fe_examples_video_clips",
            source_table="fe_examples_videos",
            udf_def=_udf(cfg),
            arguments=["video"],
            alias="clip",
        )
    assert len(conn.queries) == 1  # no plain-view fallback


def test_create_expanded_view_falls_back_to_a_plain_view() -> None:
    from tests._fakes import FakeConn, FakeTable, fake_config

    cfg = fake_config()
    conn = FakeConn(
        {"fe_examples_videos": FakeTable("fe_examples_videos", _rows(1))},
        sql_error=RuntimeError(
            "materialized views are supported only on local databases"
        ),
    )
    out = views.create_expanded_view(
        conn=conn,
        cfg=cfg,
        view_name="clips",
        source_table="fe_examples_videos",
        udf_def=_udf(cfg),
        arguments=["video"],
        alias="clip",
    )
    assert len(conn.queries) == 2
    assert conn.queries[0].startswith("CREATE MATERIALIZED VIEW")
    assert conn.queries[1].startswith("CREATE VIEW")
    assert out.materialized is False


def test_create_expanded_view_reraises_an_unrelated_failure() -> None:
    from tests._fakes import FakeConn, FakeTable, fake_config

    cfg = fake_config()
    conn = FakeConn(
        {"fe_examples_videos": FakeTable("fe_examples_videos", _rows(1))},
        sql_error=RuntimeError("connection reset by peer"),
    )
    with pytest.raises(RuntimeError, match="connection reset"):
        views.create_expanded_view(
            conn=conn,
            cfg=cfg,
            view_name="clips",
            source_table="fe_examples_videos",
            udf_def=_udf(cfg),
            arguments=["video"],
            alias="clip",
        )


def test_create_expanded_view_is_re_runnable(caplog) -> None:
    from tests._fakes import FakeConn, FakeTable, fake_config

    cfg = fake_config()
    conn = FakeConn(
        {
            "fe_examples_videos": FakeTable("fe_examples_videos", _rows(2)),
            "clips": FakeTable("clips", _rows(8)),
        }
    )
    out = views.create_expanded_view(
        conn=conn,
        cfg=cfg,
        view_name="clips",
        source_table="fe_examples_videos",
        udf_def=_udf(cfg),
        arguments=["video"],
        alias="clip",
    )
    assert conn.queries == []  # a view has no replace; leave it alone
    assert conn.registered == []
    assert out.rows == 8
    # ...and say that this run's options did not reach it, and how to rebuild.
    assert "options do not apply" in caplog.text
    assert "uv run delete-table clips" in caplog.text


def test_a_missing_source_is_refused_before_the_function_is_registered() -> None:
    from tests._fakes import FakeConn, fake_config

    cfg = fake_config()
    conn = FakeConn({})
    with pytest.raises(ValueError, match="fe_examples_video_clips does not exist"):
        views.create_function_view(
            conn=conn,
            cfg=cfg,
            view_name="fe_examples_video_frames",
            source_table="fe_examples_video_clips",
            udf_def=_udf(cfg),
            arguments=["frame"],
            output="frame_embedding",
        )
    # A registration can bake a worker env for many minutes: none happened.
    assert conn.registered == []
    assert conn.queries == []

"""Every generated command runs end-to-end against the in-memory fakes.

This does not prove the cluster accepts anything; it proves each step packages
its Function, declares the right columns in the right order, and reads back
what it wrote — with the real ``lancedb`` packaging code in the loop.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pyarrow as pa
import pytest
from click.testing import CliRunner

import fe_examples.core.spec as spec_mod
from fe_examples.examples import cli, iter_steps
from tests._fakes import FakeConn, FakeTable, fake_config
from tests.conftest import make_png

PREFIX = "fe_examples_"


def _fineweb_rows(n: int = 6) -> list[dict]:
    return [
        {
            "id": f"d{i}",
            "url": f"https://x/{i}",
            "text": f"Document {i}. " * (10 + i),
            "token_count": 250 + i,
            "score": 3.0,
        }
        for i in range(n)
    ]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A FakeConn holding every table the steps expect, patched into all step modules."""
    conn = FakeConn(
        {
            "fineweb_edu": FakeTable("fineweb_edu", _fineweb_rows()),
            f"{PREFIX}fineweb_sample": FakeTable(
                f"{PREFIX}fineweb_sample", _fineweb_rows(3)
            ),
            f"{PREFIX}images": FakeTable(
                f"{PREFIX}images",
                [
                    {"image": make_png(), "label": 1, "image_id": i, "label_cat_dog": 0}
                    for i in range(3)
                ],
            ),
            f"{PREFIX}pdfs": FakeTable(
                f"{PREFIX}pdfs", [{"doc_id": "a", "pdf_bytes": b"%PDF"}]
            ),
            f"{PREFIX}products": FakeTable(
                f"{PREFIX}products",
                [
                    {
                        "product_id": i,
                        "title": f"t{i}",
                        "description": f"desc {i}",
                        "category": "c",
                        "word_count": 2,
                    }
                    for i in range(3)
                ],
            ),
            f"{PREFIX}audio": FakeTable(
                f"{PREFIX}audio",
                [{"id": f"p{i}", "text": f"hello {i}"} for i in range(2)],
            ),
            f"{PREFIX}audio_wav": FakeTable(
                f"{PREFIX}audio_wav",
                [
                    {
                        "id": f"p{i}",
                        "text": f"hello {i}",
                        "audio": [0.0, 0.1, -0.1] * 10,
                    }
                    for i in range(2)
                ],
            ),
            f"{PREFIX}videos": FakeTable(
                f"{PREFIX}videos",
                [
                    {"video_id": f"v{i}", "video": b"\x00\x00\x00 ftypmp42"}
                    for i in range(2)
                ],
            ),
            # What openai-bulk-ingest writes, for openai-bulk-embed.
            f"{PREFIX}openai_bulk_text": FakeTable(
                f"{PREFIX}openai_bulk_text",
                [
                    {
                        "id": f"d{i}",
                        "url": f"https://x/{i}",
                        "text": f"Document {i}.",
                        "language": "en",
                        "source_token_count": 4,
                    }
                    for i in range(3)
                ],
            ),
            # The clips view frame-embed reads (chunk-videos drops it first in
            # its own test, so that it still issues the DDL).
            f"{PREFIX}video_clips": FakeTable(
                f"{PREFIX}video_clips",
                [
                    {
                        "video_id": "v0",
                        "chunk_id": i,
                        "start_sec": float(i * 5),
                        "end_sec": float(i * 5 + 5),
                        "clip_bytes": b"clip",
                        "frame": make_png(),
                    }
                    for i in range(2)
                ],
            ),
        }
    )
    cfg = fake_config()
    monkeypatch.setattr(spec_mod, "load_config", lambda *a, **k: cfg)
    for _example, step in iter_steps():
        module = importlib.import_module(step.run.__module__)
        if hasattr(module, "connect"):
            monkeypatch.setattr(module, "connect", lambda _cfg, conn=conn: conn)
    # Sibling modules some steps call into (snapshot from transcribe, ingest from reset paths).
    for name in ("fe_examples.examples.audio.snapshot",):
        module = importlib.import_module(name)
        monkeypatch.setattr(module, "connect", lambda _cfg, conn=conn: conn)
    # Never hit Hugging Face.
    import fe_examples.examples.fineweb.sample as fineweb_sample

    monkeypatch.setattr(
        fineweb_sample, "stream_rows", lambda *a, **k: iter(_fineweb_rows())
    )
    import fe_examples.core.utils.images as images_utils

    monkeypatch.setattr(
        images_utils,
        "load_hf_image_batches",
        lambda *a, **k: [
            pa.RecordBatch.from_pylist(
                [{"image": make_png(), "label": 0, "image_id": 0, "label_cat_dog": 0}]
            )
        ],
    )
    # openai-setup stores this as the Secret on the fake; nothing calls OpenAI.
    # The other OpenAI steps need the Secret to exist already, as after setup.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-key")
    conn.secrets[(("fe_examples",), "openai_api_key")] = "sk-test-not-a-key"
    # The fake fills `reachable`/`status` with placeholders, so the probe would
    # fail; its verdict is tested in test_udfs_openai.
    import fe_examples.examples.openai_api.setup as openai_setup

    monkeypatch.setattr(openai_setup, "report", lambda _row: True)
    monkeypatch.chdir(tmp_path)
    # ingest-videos reads real files; one is enough to exercise the write path.
    videos = tmp_path / "data" / "videos"
    videos.mkdir(parents=True)
    (videos / "sample.mp4").write_bytes(b"\x00\x00\x00 ftypmp42")
    # openai-bulk-report renders the newest run file; an empty run still renders.
    runs = tmp_path / "reports" / "openai_bulk"
    runs.mkdir(parents=True)
    (runs / f"{PREFIX}openai_bulk_text_20260101T000000Z.json").write_text("{}")
    return conn


STEP_ARGS: dict[str, list[str]] = {
    "fineweb-sample": ["--rows", "4"],
    "ingest-pdfs": ["--pdf-dir", "./no-such-dir"],  # → synthetic PDFs
    "export-audio": ["--out-dir", "./audio_out"],
    "demo-errors": ["--fail-every", "0"],
    "fineweb-embed": ["--no-search-demo"],
    "embed": ["--no-search-demo"],
    "embed-products": ["--no-search-demo"],
}


@pytest.mark.parametrize("key", [step.key for _, step in iter_steps()])
def test_step_runs_against_fakes(world: FakeConn, key: str) -> None:
    if key in ("snapshot-audio", "export-audio"):
        # As after synthesize-audio.
        world.tables[f"{PREFIX}audio"].rows = [
            {"id": "p0", "text": "hi", "audio": [0.0, 0.5]}
        ]
        world.tables[f"{PREFIX}audio"]._schema = None
    if key == "chunk-videos":
        # The world holds the clips table frame-embed reads; without it the
        # 1 -> N DDL actually runs against the fake.
        world.tables.pop(f"{PREFIX}video_clips")
    command = getattr(cli, key.replace("-", "_"))
    result = CliRunner().invoke(
        command, ["--log-level", "WARNING", *STEP_ARGS.get(key, [])]
    )
    assert result.exit_code == 0, f"{key}: {result.output}\n{result.exception!r}"


def test_cli_binds_pdf_and_debug_options_to_columns(world: FakeConn) -> None:
    runner = CliRunner()
    pdf = runner.invoke(
        cli.chunk_pdfs, ["--chunk-size", "300", "--chunk-overlap", "40"]
    )
    assert pdf.exit_code == 0, pdf.output
    [chunks] = world.tables[f"{PREFIX}pdfs"].added_columns
    assert chunks.initialization == {"chunk_size": 300, "chunk_overlap": 40}

    debug = runner.invoke(cli.demo_errors, ["--fail-every", "0"])
    assert debug.exit_code == 0, debug.output
    [scores] = world.tables[f"{PREFIX}debug_demo"].added_columns
    assert scores["score"].initialization == {"fail_every": 0}


def test_cli_fixes_clip_checkpoint_on_the_version(world: FakeConn) -> None:
    result = CliRunner().invoke(
        cli.embed,
        [
            "--model-name",
            "ViT-L-14",
            "--pretrained",
            "openai",
            "--dim",
            "768",
            "--no-search-demo",
        ],
    )
    assert result.exit_code == 0, result.output
    [definition] = world.registered
    sig = definition.registration_request.signature
    assert {i.field.name: i.value for i in sig.fixed_initialization} == {
        "model_name": "ViT-L-14",
        "pretrained": "openai",
        "dim": 768,
    }
    [images] = world.tables[f"{PREFIX}images"].added_columns
    assert not images["embedding"].initialization


def _run_fineweb(*steps: tuple[str, list[str]]) -> None:
    runner = CliRunner()
    for key, args in steps:
        res = runner.invoke(
            getattr(cli, key.replace("-", "_")), ["--log-level", "WARNING", *args]
        )
        assert res.exit_code == 0, f"{key}: {res.output}\n{res.exception!r}"


def test_text_stats_after_embed_still_declares_the_sql_columns(
    world: FakeConn,
) -> None:
    _run_fineweb(
        ("fineweb-sample", ["--rows", "4"]),
        ("fineweb-embed", ["--no-search-demo"]),
        ("fineweb-text-stats", []),
    )
    table = world.tables[f"{PREFIX}fineweb_sample"]
    assert list(table.computed_declared[0]) == [
        "char_count",
        "tokens_per_kchar",
        "is_long",
    ]
    assert {"embedding", "char_count", "type_token_ratio"} <= set(table.schema.names)
    assert f"{PREFIX}fineweb_sample__word_count" not in world.tables


def test_fineweb_chain_declares_sql_before_function(world: FakeConn) -> None:
    runner = CliRunner()
    for key in ("fineweb-sample", "fineweb-sql-features", "fineweb-text-stats"):
        res = runner.invoke(
            getattr(cli, key.replace("-", "_")),
            ["--log-level", "WARNING", "--rows", "4"]
            if key == "fineweb-sample"
            else ["--log-level", "WARNING"],
        )
        assert res.exit_code == 0, res.output
    table = world.tables[f"{PREFIX}fineweb_sample"]
    assert table.computed_declared[0] == {
        "char_count": "length(text)",
        "tokens_per_kchar": "token_count * 1000.0 / length(text)",
        "is_long": "token_count > 1000",
    }
    assert {"word_count", "sentence_count", "avg_word_len", "type_token_ratio"} <= set(
        table.schema.names
    )
    assert "fineweb_edu" not in world.dropped
    assert world.tables["fineweb_edu"].added_columns == []


def _image_info_then_embed() -> None:
    runner = CliRunner()
    assert runner.invoke(cli.image_info, ["--log-level", "WARNING"]).exit_code == 0
    res = runner.invoke(cli.embed, ["--log-level", "WARNING", "--no-search-demo"])
    assert res.exit_code == 0, res.output


def test_images_second_binding_lands_on_the_table(world: FakeConn) -> None:
    _image_info_then_embed()
    table = world.tables[f"{PREFIX}images"]
    assert {"file_size", "embedding"} <= set(table.schema.names)
    assert f"{PREFIX}images__embedding" not in world.tables


def test_images_second_binding_clones_when_refused(world: FakeConn) -> None:
    world.tables[f"{PREFIX}images"].refuses_after_binding = True
    _image_info_then_embed()
    assert f"{PREFIX}images__embedding" in world.tables
    clone = world.tables[f"{PREFIX}images__embedding"]
    assert "embedding" in clone.schema.names and "file_size" not in clone.schema.names


def test_transcribe_snapshots_when_missing(world: FakeConn) -> None:
    world.tables.pop(f"{PREFIX}audio_wav")
    world.tables[f"{PREFIX}audio"].rows = [
        {"id": "p0", "text": "hi", "audio": [0.0, 0.5]}
    ]
    world.tables[f"{PREFIX}audio"]._schema = None
    res = CliRunner().invoke(cli.transcribe_audio, ["--log-level", "WARNING"])
    assert res.exit_code == 0, res.output
    assert f"{PREFIX}audio_wav" in world.created
    assert "transcript" in world.tables[f"{PREFIX}audio_wav"].schema.names


def test_export_reads_the_prompts_table_not_the_copy(
    world: FakeConn, tmp_path: Path
) -> None:
    # The WAV copy (p0, p1) is older than the prompts table.
    world.tables[f"{PREFIX}audio"].rows = [
        {"id": "only", "text": "hi", "audio": [0.0, 0.5, -0.5]}
    ]
    world.tables[f"{PREFIX}audio"]._schema = None
    res = CliRunner().invoke(
        cli.export_audio, ["--log-level", "WARNING", "--out-dir", str(tmp_path)]
    )
    assert res.exit_code == 0, res.output
    assert [p.name for p in tmp_path.glob("*.wav")] == ["only.wav"]


def test_transcribe_warns_when_the_copy_is_stale(world: FakeConn, caplog) -> None:
    world.tables[f"{PREFIX}audio"].rows = [
        {"id": f"p{i}", "text": "hi", "audio": [0.1]} for i in range(3)
    ]
    world.tables[f"{PREFIX}audio"]._schema = None
    res = CliRunner().invoke(cli.transcribe_audio, ["--log-level", "WARNING"])
    assert res.exit_code == 0, res.output
    assert "holds 2 waveforms but fe_examples_audio now has 3" in caplog.text
    assert "run snapshot-audio" in caplog.text


def test_export_writes_wav_files(world: FakeConn, tmp_path: Path) -> None:
    world.tables[f"{PREFIX}audio"].rows = [
        {"id": f"p{i}", "text": "hi", "audio": [0.0, 0.1, -0.1]} for i in range(2)
    ]
    world.tables[f"{PREFIX}audio"]._schema = None
    res = CliRunner().invoke(
        cli.export_audio, ["--log-level", "WARNING", "--out-dir", str(tmp_path / "wav")]
    )
    assert res.exit_code == 0, res.output
    assert sorted(p.name for p in (tmp_path / "wav").glob("*.wav")) == [
        "p0.wav",
        "p1.wav",
    ]


def test_demo_errors_reports_the_failed_job(world: FakeConn) -> None:
    from tests._fakes import FakeFailure, FakeJob

    failing = FakeJob(
        "job-bad",
        state="failed",
        failure=FakeFailure(
            phase="execute", message="synthetic failure for value 7", retryable=False
        ),
        events_rows=[{"state": "failed", "emitted_by": "w1"}],
    )
    world.jobs["job-bad"] = failing
    create = world.create_table

    def create_failing(name, data=None, **kwargs):
        # demo-errors re-seeds its table; the new one's refresh fails.
        table = create(name, data, **kwargs)
        if name == f"{PREFIX}debug_demo":
            table._refresh_job = failing
        return table

    world.create_table = create_failing
    res = CliRunner().invoke(cli.demo_errors, ["--log-level", "INFO"])
    assert res.exit_code == 0, f"{res.output}\n{res.exception!r}"

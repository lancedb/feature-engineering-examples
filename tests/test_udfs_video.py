"""The ``video_clips`` chunker Function: body, packaging metadata, artifact exec.

The body needs PyAV to do anything, which the client does not install (it is a
worker pin). What is testable offline is the contract the 1 → N view depends
on: a *list* output, the neutral empty list for unusable input, a reader-access
input, and a packaging shape the real packager accepts.
"""

from __future__ import annotations

import base64
import io
import json

import pyarrow as pa

from fe_examples.core.functions import describe_udf
from fe_examples.core.package_specs import video_pip
from fe_examples.examples import video as video_example
from fe_examples.examples.video import clips
from fe_examples.examples.video.chunk import clip_projection


class FakeBlobReader(io.RawIOBase):
    """The ``BlobReader`` surface the worker passes in, over in-memory bytes."""

    def __init__(self, payload: bytes) -> None:
        super().__init__()
        self._payload = payload
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def size(self) -> int:
        return len(self._payload)

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._position = offset
        elif whence == io.SEEK_CUR:
            self._position += offset
        else:
            self._position = len(self._payload) + offset
        return self._position

    def read_range(self, offset: int, length: int) -> bytes:
        return self._payload[offset : offset + length]

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = len(self._payload) - self._position
        data = self.read_range(self._position, size)
        self._position += len(data)
        return data

    def readinto(self, buffer) -> int:
        view = memoryview(buffer).cast("B")
        data = self.read(len(view))
        view[: len(data)] = data
        return len(data)


def _artifact_source(udf_def) -> str:
    return base64.b64decode(udf_def.registration_request.artifact.content.data).decode()


# --- body ---------------------------------------------------------------------


def test_video_clips_returns_an_empty_list_for_unusable_input() -> None:
    # A row that produces nothing simply contributes no rows to the view; it
    # must never raise, since a raising row fails the whole refresh job.
    assert clips.video_clips(None) == []
    assert clips.video_clips(FakeBlobReader(b"")) == []
    assert clips.video_clips(FakeBlobReader(b"not a video at all")) == []


# --- packaging -----------------------------------------------------------------


def test_video_clips_packages_as_a_list_output(cfg) -> None:
    udf_def = clips.build_video_clips_udf(cfg)
    rr = udf_def.registration_request
    assert rr.name == "video_clips"
    # A Function in FROM position must return a list: each element is one row.
    # The exact Arrow type travels as JSON, so the list wrapper is asserted there.
    assert rr.signature.output.kind == "scalar"
    arrow_type = json.loads(rr.signature.output.arrow_type)
    assert arrow_type["type"] == "list"
    item = arrow_type["fields"][0]
    assert item["name"] == "item" and item["type"]["type"] == "struct"
    assert [f["name"] for f in item["type"]["fields"]] == list(clips.CLIP_FIELDS)
    assert [p.name for p in rr.signature.inputs] == ["video"]
    assert rr.signature.inputs[0].nullable is True
    # A `bytes` parameter is materialized into the input row, and one real
    # video is an order of magnitude over the executor's per-row budget:
    #   single input row exceeds budget after compaction: rows=1,
    #   observed_bytes=619091704, budget_bytes=139586437
    # Blob V2 + a `BlobReader` annotation streams it out of the column instead.
    assert rr.signature.inputs[0].arrow_type == "blob_v2"
    assert rr.signature.inputs[0].blob_access == "reader"
    assert rr.runtime.environment.packages == tuple(video_pip())
    assert "av==" in " ".join(rr.runtime.environment.packages)


def test_video_clips_overrides_bake_in_new_literals(cfg) -> None:
    default = clips.build_video_clips_udf(cfg)
    tuned = clips.build_video_clips_udf(cfg, clip_seconds=2.5, max_clips=4)
    assert "CLIP_SECONDS = 2.5" in _artifact_source(tuned)
    assert "MAX_CLIPS = 4" in _artifact_source(tuned)
    # A different constant is a different content-addressed version.
    assert (
        default.registration_request.artifact.digest
        != tuned.registration_request.artifact.digest
    )


def test_video_clips_artifact_runs_as_a_worker_would(cfg, monkeypatch) -> None:
    import sys
    import types

    source = _artifact_source(clips.build_video_clips_udf(cfg))
    # lancedb 0.42 packages a BlobReader annotation as an import of the worker
    # runtime's own `lance_blob` module, which only exists on a worker.
    assert "from lance_blob import BlobReader" in source
    worker_module = types.ModuleType("lance_blob")
    worker_module.BlobReader = FakeBlobReader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lance_blob", worker_module)
    namespace: dict = {}
    exec(compile(source, "<udf>", "exec"), namespace)
    assert namespace["video_clips"](None) == []
    assert namespace["video_clips"](FakeBlobReader(b"nope")) == []


def test_video_clips_bounds_what_one_row_can_produce(cfg) -> None:
    """The downscale constants are the output half of the budget story."""
    source = _artifact_source(clips.build_video_clips_udf(cfg))
    assert f"CLIP_WIDTH = {clips.CLIP_WIDTH}" in source
    assert f"CLIP_BITRATE = {clips.CLIP_BITRATE}" in source
    # 20 clips x 5s at 800 kbit/s is ~10 MB against a ~133 MB per-row budget.
    budget = 139_586_437
    assert budget > clips.MAX_CLIPS * clips.CLIP_SECONDS * clips.CLIP_BITRATE / 8


def test_describe_udf_mentions_the_list_output(cfg) -> None:
    text = describe_udf(clips.build_video_clips_udf(cfg))
    assert "video_clips" in text and "list" in text


# --- step wiring ----------------------------------------------------------------


def test_clip_projection_qualifies_each_produced_field() -> None:
    assert clip_projection() == [
        "video_id",
        "clip.chunk_id",
        "clip.start_sec",
        "clip.end_sec",
        "clip.clip_bytes",
        "clip.frame",
    ]
    assert clip_projection("c", ("video_id", "source"))[:2] == ["video_id", "source"]


def test_video_example_is_registered_with_its_three_steps() -> None:
    assert [s.key for s in video_example.EXAMPLE.steps] == [
        "ingest-videos",
        "chunk-videos",
        "frame-embed",
    ]
    assert video_example.EXAMPLE.modality == "video"
    # frame-embed registers a model Function, so it gets the --gpu option.
    assert video_example.FRAME_EMBED.gpu is True
    assert video_example.CHUNK.gpu is False


def test_frame_embed_makes_a_view_with_clip_in_its_select(monkeypatch, cfg) -> None:
    """A materialized view refuses Function columns, so CLIP goes in a view's SELECT."""
    from fe_examples.examples.video import frame_embed
    from tests._fakes import FakeConn, FakeTable

    clips = FakeTable("fe_examples_video_clips", [{"video_id": "v0", "frame": b"x"}])
    conn = FakeConn({"fe_examples_video_clips": clips})
    monkeypatch.setattr(frame_embed, "connect", lambda _cfg: conn)
    frame_embed.run(cfg)
    assert clips.added_columns == []  # nothing bound on the clips view
    [sql] = conn.queries
    assert sql.startswith(
        "CREATE MATERIALIZED VIEW fe_examples_video_frames AS SELECT "
    )
    assert (
        "clip_image_embedding(frame) AS frame_embedding FROM fe_examples_video_clips"
        in sql
    )
    assert "clip_bytes" not in sql
    assert conn.drained == conn.queries
    assert video_example.FRAME_EMBED.tables == ("video_clips", "video_frames")


def test_a_checkpoint_for_a_sql_call_is_baked_into_its_own_version(cfg) -> None:
    from fe_examples.examples._shared.clip import build_clip_udf

    def digest(**kw):
        return build_clip_udf(cfg, **kw).registration_request.artifact.digest

    default = digest()
    assert digest(model_name="ViT-L-14") != default
    assert digest(pretrained="openai") != default
    assert digest() == default  # the images example's version is unchanged


def test_video_schema_stores_the_video_as_a_blob() -> None:
    from lancedb.schema import is_blob_v2_field

    from fe_examples.examples.video.ingest import VIDEO_SCHEMA

    # The column the chunker's `BlobReader` streams from; a plain `binary`
    # column would put the whole file in the Function's input row.
    assert is_blob_v2_field(VIDEO_SCHEMA.field("video"))
    assert VIDEO_SCHEMA.field("video").nullable
    assert VIDEO_SCHEMA.field("video_id").type == pa.string()


def test_video_batches_inline_each_file_as_a_blob(tmp_path) -> None:
    from fe_examples.examples.video.ingest import VIDEO_SCHEMA, video_batches

    payloads = {"one": b"\x00\x00\x00 ftypmp42", "two": b"second video"}
    for stem, payload in payloads.items():
        (tmp_path / f"{stem}.mp4").write_bytes(payload)
    paths = sorted(tmp_path.glob("*.mp4"))

    [batch] = video_batches(paths, frag_size=10)
    assert batch.schema == VIDEO_SCHEMA
    assert batch.column("video_id").to_pylist() == ["one", "two"]
    # An inline blob sets `data` only: `position`/`size` address an external
    # `uri` and must be set together or not at all.
    stored = batch.column("video").storage.to_pylist()
    assert [v["data"] for v in stored] == list(payloads.values())
    assert all(v["uri"] is None and v["position"] is None for v in stored)
    # frag_size splits files across batches, one fragment each by default.
    assert [b.num_rows for b in video_batches(paths, frag_size=1)] == [1, 1]


def test_video_batches_read_each_file_only_when_its_batch_is_due(tmp_path) -> None:
    from fe_examples.examples.video.ingest import video_batches

    for stem in ("a", "b"):
        (tmp_path / f"{stem}.mp4").write_bytes(b"x")
    paths = sorted(tmp_path.glob("*.mp4"))
    batches = video_batches(paths)
    assert next(batches).column("video_id").to_pylist() == ["a"]
    (tmp_path / "b.mp4").write_bytes(b"read late")  # not read yet
    stored = next(batches).column("video").storage.to_pylist()
    assert stored[0]["data"] == b"read late"


def test_list_videos_skips_hidden_files_and_ids_stay_unique(tmp_path) -> None:
    from fe_examples.examples.video.ingest import list_videos, video_ids

    for name in ("clip.mp4", "clip.mov", "._clip.mp4", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "dir.mp4").mkdir()
    paths = list_videos(str(tmp_path))
    assert [p.name for p in paths] == ["clip.mov", "clip.mp4"]
    assert video_ids(paths) == ["clip", "clip-1"]

"""The ``video_clips`` chunker Function: body, packaging metadata, artifact exec.

The body needs PyAV to do anything, which the client does not install (it is a
worker pin). What is testable offline is the contract the 1 → N view depends
on: a *list* output, the neutral empty list for unusable input, and a packaging
shape the real packager accepts.
"""

from __future__ import annotations

import base64
import json

import pyarrow as pa

from fe_examples.core.functions import describe_udf
from fe_examples.core.package_specs import video_pip
from fe_examples.examples import video as video_example
from fe_examples.examples.video import clips
from fe_examples.examples.video.chunk import clip_projection


def _artifact_source(udf_def) -> str:
    return base64.b64decode(udf_def.registration_request.artifact.content.data).decode()


# --- body ---------------------------------------------------------------------


def test_video_clips_returns_an_empty_list_for_unusable_input() -> None:
    # A row that produces nothing simply contributes no rows to the view; it
    # must never raise, since a raising row fails the whole refresh job.
    assert clips.video_clips(None) == []
    assert clips.video_clips(b"") == []
    assert clips.video_clips(b"not a video at all") == []


# --- packaging -----------------------------------------------------------------


def test_video_clips_packages_as_a_list_output(cfg) -> None:
    udf_def = clips.build_video_clips_udf(cfg)
    rr = udf_def.registration_request
    assert rr.name == "fe_examples.video_clips"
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
    # 0.41 tags a binary input with how the worker receives it.
    assert rr.signature.inputs[0].blob_access == "bytes"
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


def test_video_clips_artifact_runs_as_a_worker_would(cfg) -> None:
    source = _artifact_source(clips.build_video_clips_udf(cfg))
    namespace: dict = {}
    exec(compile(source, "<udf>", "exec"), namespace)
    assert namespace["video_clips"](None) == []
    assert namespace["video_clips"](b"nope") == []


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


def test_video_schema_uses_plain_binary() -> None:
    from fe_examples.examples.video.ingest import VIDEO_SCHEMA

    assert VIDEO_SCHEMA.field("video").type == pa.binary()
    assert VIDEO_SCHEMA.field("video_id").type == pa.string()

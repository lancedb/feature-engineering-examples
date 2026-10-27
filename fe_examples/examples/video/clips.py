"""The video chunker Function: one video row in, one row per clip out.

This is the Function that goes in a view's ``FROM`` position (see
``fe_examples/core/views.py``). It returns ``list<struct>``; the server turns
each element into a row of the clips table.

Geneva spelled the same thing ``@geneva.chunker`` + ``create_udtf_view``.
Feature Engineering V2 M1 had no table function at all, which is why this
example was deferred; 0.41 reinstates it as a Function in ``FROM`` position, so
the chunker is an ordinary registered Function with a list output.

Decoding uses PyAV. Each clip carries its own re-encoded bytes and a PNG of its
start frame, so the frame feature steps bind to plain ``binary`` columns exactly
as the images example does.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import video_pip
from fe_examples.core.types import input_schema, list_of_struct, nullable_input

CLIP_SECONDS = 5.0
MAX_CLIPS = 20

# Result fields of each produced clip; the view projects them as columns.
CLIP_FIELDS = ("chunk_id", "start_sec", "end_sec", "clip_bytes", "frame")


def video_clips(video: bytes) -> list:
    """Fixed-length clips of a video, each with its start frame as a PNG.

    NULL or undecodable input yields an empty list — the row simply produces no
    clips. Never raises: a raising row fails the whole refresh job.
    """
    from io import BytesIO

    if video is None or len(video) == 0:
        return []
    try:
        # Worker-only: `av` is a pip pin for the remote environment, never a
        # client dependency, so it does not resolve when type-checking here.
        import av  # ty: ignore[unresolved-import]
    except ImportError:
        return []

    try:
        container = av.open(BytesIO(video))
    except Exception:
        return []

    out = []
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        duration = float(container.duration or 0) / 1_000_000.0
        if duration <= 0:
            return []

        starts = []
        position = 0.0
        while position < duration and len(starts) < MAX_CLIPS:
            starts.append(position)
            position += CLIP_SECONDS

        for chunk_id, start in enumerate(starts):
            end = min(start + CLIP_SECONDS, duration)
            frame_png = b""
            clip_bytes = b""
            try:
                container.seek(int(start * 1_000_000), any_frame=False)
                first = None
                buffer = BytesIO()
                output = av.open(buffer, mode="w", format="mp4")
                out_stream = output.add_stream(
                    "libx264", rate=int(stream.average_rate or 25)
                )
                out_stream.width = stream.codec_context.width
                out_stream.height = stream.codec_context.height
                out_stream.pix_fmt = "yuv420p"
                for frame in container.decode(stream):
                    moment = float(frame.pts * stream.time_base) if frame.pts else 0.0
                    if moment < start:
                        continue
                    if moment >= end:
                        break
                    if first is None:
                        first = frame
                    for packet in out_stream.encode(frame):
                        output.mux(packet)
                for packet in out_stream.encode():
                    output.mux(packet)
                output.close()
                clip_bytes = buffer.getvalue()
                if first is not None:
                    image_buffer = BytesIO()
                    first.to_image().save(image_buffer, format="PNG")
                    frame_png = image_buffer.getvalue()
            except Exception:
                clip_bytes = b""
                frame_png = b""
            out.append(
                {
                    "chunk_id": int(chunk_id),
                    "start_sec": float(start),
                    "end_sec": float(end),
                    "clip_bytes": clip_bytes,
                    "frame": frame_png,
                }
            )
    except Exception:
        return out
    finally:
        try:
            container.close()
        except Exception:
            pass
    return out


def build_video_clips_udf(
    cfg: Any,
    *,
    gpu: bool | None = None,
    clip_seconds: float = 0.0,
    max_clips: int = 0,
):
    """Package ``video_clips`` for registration.

    ``clip_seconds`` / ``max_clips`` are baked in as literals (a new
    content-addressed version per combination), the same ``globals_override``
    idiom the other builders use.
    """
    overrides: dict[str, Any] = {}
    if clip_seconds:
        overrides["CLIP_SECONDS"] = float(clip_seconds)
    if max_clips:
        overrides["MAX_CLIPS"] = int(max_clips)
    return package_udf(
        video_clips,
        cfg=cfg,
        name="video_clips",
        input_schema=input_schema(nullable_input("video", pa.binary())),
        output_schema=list_of_struct(
            "clips",
            chunk_id=pa.int32(),
            start_sec=pa.float64(),
            end_sec=pa.float64(),
            clip_bytes=pa.binary(),
            frame=pa.binary(),
        ),
        pip=video_pip(),
        gpu=gpu,
        globals_override=overrides,
    )

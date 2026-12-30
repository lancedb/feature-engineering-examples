"""The video chunker Function: one video row in, one row per clip out.

The view calls a specific version inside ``UNNEST`` in its ``FROM`` clause
(see ``fe_examples/core/views.py``). Each element of the returned
``list<struct>`` becomes one row in the clips table.

Decoding uses PyAV. Two things keep a real video inside the executor's budgets,
and both are the reason the first version of this Function died with
``resource_exhausted`` on a 619 MB file:

* **The input is a** ``BlobReader``, not ``bytes``. Bytes are materialized into
  the row handed to the Function, and a single row may not exceed ~133 MB. A
  reader pulls ranges out of the Blob V2 column instead, so the row carries a
  descriptor and the body streams what it decodes.
* **The output is downscaled.** Each clip is re-encoded at :data:`CLIP_WIDTH`
  and :data:`CLIP_BITRATE`, so ``MAX_CLIPS`` clips are tens of megabytes rather
  than the hundreds a stream copy of 1080p would produce.

Each clip still carries its own bytes and a PNG of its start frame, so the
frame feature steps bind to plain ``binary`` columns exactly as the images
example does.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import BlobReader, function

from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.package_specs import video_pip
from fe_examples.core.types import blob_column, input_schema, list_of_struct

CLIP_SECONDS = 5.0
MAX_CLIPS = 20
# Width of a re-encoded clip (height follows the source aspect) and its
# bitrate. Together these bound the payload one input row produces: 20 clips of
# 5s at 800 kbit/s is ~10 MB of video plus a downscaled PNG each, against a
# per-row budget of ~133 MB. A source narrower than this is never upscaled.
CLIP_WIDTH = 640
CLIP_BITRATE = 800_000

# Result fields of each produced clip; the view projects them as columns.
CLIP_FIELDS = ("chunk_id", "start_sec", "end_sec", "clip_bytes", "frame")


class video_clips:
    """Decode in timestamp order so the BlobReader only needs one pass.

    Return an empty list for NULL or undecodable input. Each list item
    becomes one row in the view.
    """

    def __init__(self, clip_seconds: float, max_clips: int):
        self.clip_seconds = clip_seconds
        self.max_clips = max_clips

    def __call__(self, video: BlobReader) -> list:
        import itertools
        from io import BytesIO

        def clip_index(frame):
            """Which clip a frame belongs to, from its presentation timestamp."""
            return int(frame.time // self.clip_seconds)

        def seal(output, encoder, buffer, first, index, duration):
            """Close one clip's encoder and return the row it produced."""
            clip_bytes = b""
            try:
                for packet in encoder.encode():
                    output.mux(packet)
                output.close()
                clip_bytes = buffer.getvalue()
            except Exception:  # a clip that will not encode is an empty clip
                clip_bytes = b""
            frame_png = b""
            if first is not None:
                try:
                    image_buffer = BytesIO()
                    first.to_image().save(image_buffer, format="PNG")
                    frame_png = image_buffer.getvalue()
                except Exception:  # same, for the start frame
                    frame_png = b""
            start = index * self.clip_seconds
            end = start + self.clip_seconds
            return {
                "chunk_id": int(index),
                "start_sec": float(start),
                "end_sec": float(min(end, duration) if duration > 0 else end),
                "clip_bytes": clip_bytes,
                "frame": frame_png,
            }

        if video is None:
            return []
        try:
            # Worker-only: `av` is a pip pin for the remote environment, never a
            # client dependency, so it does not resolve when type-checking here.
            import av  # ty: ignore[unresolved-import]
        except ImportError:
            return []

        try:
            # PyAV reads the reader like any file object: `read` for the demuxer,
            # `seek` for the container's own index lookups.
            container = av.open(video)
        except Exception:  # an unopenable video produces no clips
            return []

        clips: list = []
        try:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            source_width = int(stream.codec_context.width or 0)
            source_height = int(stream.codec_context.height or 0)
            if source_width <= 0 or source_height <= 0:
                return []
            # libx264 wants even dimensions; never upscale a small source.
            width = min(source_width, CLIP_WIDTH)
            width -= width % 2
            height = max(2, round(source_height * width / source_width))
            height -= height % 2
            # PyAV 19 hands back an AVRational: float() works on it, int() does not.
            rate = round(float(stream.average_rate or 0)) or 25
            duration = float(container.duration or 0) / 1_000_000.0

            # Decoded frames arrive in timestamp order, so each clip is one
            # consecutive run of them and `groupby` is the whole fan-out.
            timed = (
                frame for frame in container.decode(stream) if frame.time is not None
            )
            for index, group in itertools.groupby(timed, clip_index):
                if index >= self.max_clips:
                    break
                buffer = BytesIO()
                output = av.open(buffer, mode="w", format="mp4")
                encoder = output.add_stream("libx264", rate=rate)
                encoder.width = width
                encoder.height = height
                encoder.pix_fmt = "yuv420p"
                encoder.bit_rate = CLIP_BITRATE
                first = None
                for frame in group:
                    if first is None:
                        first = frame.reformat(
                            width=width, height=height, format="rgb24"
                        )
                    scaled = frame.reformat(
                        width=width, height=height, format="yuv420p"
                    )
                    for packet in encoder.encode(scaled):
                        output.mux(packet)
                clips.append(seal(output, encoder, buffer, first, index, duration))
        except Exception:  # keep whatever decoded before the fault
            return clips
        finally:
            try:
                container.close()
            except Exception:  # nothing left to do with a bad handle
                pass
        return clips


def build_video_clips_udf(
    cfg: Any,
    *,
    gpu: bool = False,
    clip_seconds: float = 0.0,
    max_clips: int = 0,
):
    """Fix both settings on the version so the FROM call only needs the video."""
    return function(
        name=cfg.function("video_clips"),
        init={
            "clip_seconds": float(clip_seconds) or CLIP_SECONDS,
            "max_clips": int(max_clips) or MAX_CLIPS,
        },
        # Blob V2 + a `BlobReader` annotation: the worker streams the video out
        # of the column instead of receiving it inside the input row.
        input_schema=input_schema(blob_column("video")),
        output_schema=list_of_struct(
            "clips",
            chunk_id=pa.int32(),
            start_sec=pa.float64(),
            end_sec=pa.float64(),
            clip_bytes=pa.binary(),
            frame=pa.binary(),
        ),
        pip=video_pip(),
        env=DEFAULT_WORKER_ENV,
        gpu=gpu,
    )(video_clips)

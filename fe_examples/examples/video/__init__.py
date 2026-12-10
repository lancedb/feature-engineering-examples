"""Video clip pipeline — chunk videos into clips, then embed each start frame.

Deferred through Feature Engineering V2 M1, restored by lancedb 0.41.

M1 registered scalar Functions only (one row in, one row out), so there was no
way to turn one video row into many clip rows and therefore no clips table to
compute frame features on. 0.41 lets a registered Function sit in a view's
``FROM`` position, where it yields one row per element it returns — the 1 → N
primitive geneva spelled ``@geneva.chunker`` + ``create_udtf_view``.

So ``chunk-videos`` registers an ordinary Function returning
``list<struct{chunk_id, start_sec, end_sec, clip_bytes, frame}>`` and expands
``videos`` through it into a materialized view. A materialized view takes no
Function columns of its own, so ``frame-embed`` makes a second one over it whose
SELECT calls the *same* OpenCLIP Function the images example binds as a column.

The chunker reads its input through a ``BlobReader`` and downscales what it
emits: a Function input row is budgeted at ~133 MB, which a real video is an
order of magnitude over in either direction. See the example's README.
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.video import chunk, frame_embed, ingest

_HELP = COMMON_HELP | {
    "video_dir": "Local directory of video files (*.mp4, *.mov, *.m4v, *.webm).",
    "clip_seconds": "Seconds per clip (0 = the default, 5).",
    "max_clips": "Cap on clips per video (0 = the default, 20).",
    "materialized": "Create a MATERIALIZED VIEW; falls back to a plain VIEW if refused.",
    "model_name": (
        "OpenCLIP architecture (empty = ViT-B-32). Another one is baked into its "
        "own Function version: a SQL call passes no initialization values."
    ),
    "pretrained": "OpenCLIP pretrained tag (empty = laion2b_s34b_b79k).",
    "dim": "The model's embedding width (0 = 512, ViT-B-32's). Set it with a model of another width: the Function refuses a mismatch.",
}

INGEST = Step(
    key="ingest-videos",
    title="Ingest videos",
    description=(
        "Load every video under `--video-dir` into a `videos` table (`video_id` "
        "+ `video` as a Blob V2 column), one fragment per file. The blob column "
        "is what lets the chunker stream a file far larger than a Function "
        "input row. There is no synthetic fallback: generating a video needs an "
        "encoder the base install does not carry."
    ),
    run=ingest.run,
    tables=(ingest.TABLE,),
    params=params_from_signature(ingest.run, help=_HELP),
)

CHUNK = Step(
    key="chunk-videos",
    title="Chunk videos into clips (1 → N)",
    description=(
        "Register the `video_clips` Function (PyAV) and expand `videos` through "
        "it with `FROM videos, video_clips(video) AS clip`, which emits one row "
        "per clip. This is the table-function primitive M1 lacked — the reason "
        "this example was deferred. The Function takes a `BlobReader` and "
        "downscales each clip, so neither side of the row exceeds its budget."
    ),
    run=chunk.run,
    requires="run ingest-videos first",
    tables=(ingest.TABLE, chunk.CLIPS_TABLE),
    params=params_from_signature(
        chunk.run,
        help=_HELP,
        bounds={"clip_seconds": (0, None), "max_clips": (0, None)},
    ),
)

FRAME_EMBED = Step(
    key="frame-embed",
    title="Embed clip start frames",
    description=(
        "Create a second materialized view, `video_frames`, over the clips, "
        "whose SELECT calls the shared OpenCLIP Function on each clip's start "
        "`frame` (a materialized view refuses Function columns). The same "
        "Function the images example binds as a column; no video-specific one."
    ),
    run=frame_embed.run,
    requires="run chunk-videos first",
    tables=(chunk.CLIPS_TABLE, frame_embed.FRAMES_TABLE),
    gpu=True,
    params=params_from_signature(
        frame_embed.run, help=_HELP, bounds={"dim": (0, None)}
    ),
)

EXAMPLE = Example(
    name="video",
    title="Video clips (1 → N chunking)",
    description=(
        "Chunk videos into clips with a Function in a view's `FROM` position, "
        "then CLIP-embed each clip's start frame. Chunking is a table function "
        "(1 row → N rows), which Feature Engineering V2 gained in lancedb "
        "0.41.\n\n"
        "Order: **ingest-videos → chunk-videos → frame-embed**."
    ),
    modality="video",
    steps=(INGEST, CHUNK, FRAME_EMBED),
)

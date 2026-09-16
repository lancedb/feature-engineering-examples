"""Video example — deferred to Feature Engineering V2 M2.

The Geneva video pipeline chunked each video into clips with a *chunker* UDTF
(one input row → many output rows) refreshed through a UDTF materialized view.
FEv2 M1 registers scalar Functions only (one row in, one row out), so there is
no clips table to compute frame features on. The frame stages (CLIP embedding,
BLIP caption, OpenPose) are ordinary scalar Functions over a ``frame`` bytes
column and port directly once a chunking primitive exists; see README.md here.
"""

from __future__ import annotations

from fe_examples.core.spec import Example

EXAMPLE = Example(
    name="video",
    title="Video clips (deferred to M2)",
    description=(
        "Chunking a video into clips is a table function (1 → N rows), which "
        "Feature Engineering V2 does not expose yet. The frame-level Functions "
        "(embed, caption, pose) are scalar and will port as soon as a clips table "
        "can be produced. See `fe_examples/examples/video/README.md`."
    ),
    modality="video",
    steps=(),
)

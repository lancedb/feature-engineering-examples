"""A pure-Python struct Function over an encoded image, and its builder.

One Function returns a named struct that expands into four sibling columns: ``file_size``, ``width``,
``height`` and ``mode``. Needs only Pillow on the worker.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.package_specs import imageinfo_pip
from fe_examples.core.types import input_schema, nullable_input, struct_out

# Result fields of the named-struct output, in declaration order. The step
# expands them into sibling columns of the same names.
INFO_FIELDS = ("file_size", "width", "height", "mode")


def image_info(image: bytes) -> dict:
    """Byte size, pixel dimensions and PIL mode of an encoded image.

    NULL input yields zeros and an empty mode; bytes Pillow cannot decode keep
    their ``file_size`` but report zero dimensions (never raise: a raising row
    fails the whole refresh job).
    """
    from io import BytesIO

    if image is None:
        return {"file_size": 0, "width": 0, "height": 0, "mode": ""}
    raw = bytes(image)
    try:
        from PIL import Image

        with Image.open(BytesIO(raw)) as img:
            width, height = img.size
            mode = str(img.mode)
    except Exception:  # noqa: BLE001 - undecodable bytes are data, not a job failure
        return {"file_size": len(raw), "width": 0, "height": 0, "mode": ""}
    return {
        "file_size": len(raw),
        "width": int(width),
        "height": int(height),
        "mode": mode,
    }


def build_image_info_udf(cfg: Any):
    """Package :func:`image_info` (binary in, named struct out)."""
    return function(
        name=cfg.function("image_info"),
        input_schema=input_schema(nullable_input("image", pa.binary())),
        output_schema=struct_out(
            file_size=pa.int64(),
            width=pa.int32(),
            height=pa.int32(),
            mode=pa.string(),
        ),
        pip=imageinfo_pip(),
        env=DEFAULT_WORKER_ENV,
        gpu=False,  # CPU work: never takes the config's GPU marker
    )(image_info)

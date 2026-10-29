"""Hugging Face image loading for the images example."""

from __future__ import annotations

import logging
from io import BytesIO

import pyarrow as pa

logger = logging.getLogger(__name__)


def load_hf_image_batches(
    dataset_name: str, split: str, num_images: int, frag_size: int
) -> list[pa.RecordBatch]:
    """Load images from a Hugging Face dataset into PyArrow record batches.

    Each image is PNG-encoded into the ``image`` column as plain ``binary`` (the
    Arrow type a ``bytes``-annotated Function input maps to).
    """
    from datasets import load_dataset

    batches: list[pa.RecordBatch] = []
    batch = []
    dataset = load_dataset(dataset_name, split=f"{split}[:{num_images}]")
    for idx, row in enumerate(dataset):
        image = row["image"]
        buf = BytesIO()
        image.save(buf, format="PNG")
        out = {
            "image": buf.getvalue(),
            "label": row.get("label"),
            "image_id": row.get("image_id", idx),
            "label_cat_dog": row.get("label_cat_dog"),
        }
        batch.append(out)
        if len(batch) >= frag_size:
            batches.append(pa.RecordBatch.from_pylist(batch))
            batch = []
    if batch:
        batches.append(pa.RecordBatch.from_pylist(batch))
    return batches

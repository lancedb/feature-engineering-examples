"""Step: load Hugging Face images into a prefixed ``images`` table."""

from __future__ import annotations

import logging
import os

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.tables import write_table

logger = logging.getLogger(__name__)

# The table every image step works on (before the config table_prefix), and
# its image column.
TABLE = "images"
IMAGE_COLUMN = "image"

# Where the images come from: Oxford-IIIT Pets, whose rows carry the label
# columns the ingest keeps.
HF_DATASET = "timm/oxford-iiit-pet"
HF_SPLIT = "train"
FRAG_SIZE = 25  # images per write


def run(cfg: Config, *, num_images: int = 75) -> None:
    """Replace the table with ``num_images`` PNG-encoded images.

    Each row carries ``image`` (plain ``binary``, the Arrow type a ``bytes``
    Function input binds to), ``label``, ``image_id`` and ``label_cat_dog``.
    """
    # Keep dataset downloads out of the default ~/.cache; must be set before
    # `datasets` is imported (inside load_hf_image_batches).
    os.environ.setdefault("HF_HOME", "./hf_cache")

    from fe_examples.core.utils.images import load_hf_image_batches

    conn = connect(cfg)
    target = cfg.table(TABLE)
    logger.info(
        "loading %d images from %s[%s] -> %s", num_images, HF_DATASET, HF_SPLIT, target
    )
    batches = load_hf_image_batches(
        dataset_name=HF_DATASET,
        split=HF_SPLIT,
        num_images=num_images,
        frag_size=FRAG_SIZE,
    )
    if not batches:
        raise RuntimeError(f"no images loaded from {HF_DATASET}[{HF_SPLIT}]")

    table = write_table(conn, target, batches)
    table.checkout_latest()
    logger.info("%s has %d rows", target, table.count_rows())
    rows = table.search().select(["image_id", "label", "image"]).limit(5).to_list()
    logger.info("sample:\n%s", format_sample(rows))

"""Step: load Hugging Face images into a prefixed ``images`` table."""

from __future__ import annotations

import logging
import os

from fe_examples.core.common import connect, format_sample
from fe_examples.core.config import Config
from fe_examples.core.tables import write_table

logger = logging.getLogger(__name__)


def run(
    cfg: Config,
    *,
    table_name: str = "images",
    num_images: int = 75,
    frag_size: int = 25,
    hf_dataset: str = "timm/oxford-iiit-pet",
    hf_split: str = "train",
    overwrite: bool = True,
    table_write_retries: int = 5,
    table_write_retry_sleep_s: float = 2.0,
) -> None:
    """Create the table and stream PNG-encoded images into it.

    Each row carries ``image`` (plain ``binary``, the Arrow type a ``bytes``
    Function input binds to), ``label``, ``image_id`` and ``label_cat_dog``.
    """
    # Keep dataset downloads out of the default ~/.cache; must be set before
    # `datasets` is imported (inside load_hf_image_batches).
    os.environ.setdefault("HF_HOME", "./hf_cache")

    from fe_examples.core.utils.images import load_hf_image_batches

    conn = connect(cfg)
    target = cfg.table(table_name)
    logger.info(
        "loading %d images from %s[%s] -> %s", num_images, hf_dataset, hf_split, target
    )
    batches = load_hf_image_batches(
        dataset_name=hf_dataset,
        split=hf_split,
        num_images=num_images,
        frag_size=frag_size,
    )
    if not batches:
        raise RuntimeError(f"no images loaded from {hf_dataset}[{hf_split}]")

    table = write_table(
        conn,
        target,
        batches,
        overwrite=overwrite,
        retries=table_write_retries,
        sleep_s=table_write_retry_sleep_s,
    )
    table.checkout_latest()
    logger.info("%s has %d rows", target, table.count_rows())
    rows = table.search().select(["image_id", "label", "image"]).limit(5).to_list()
    logger.info("sample:\n%s", format_sample(rows))

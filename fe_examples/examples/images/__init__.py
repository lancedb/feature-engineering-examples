"""Image feature pipeline — a self-contained example.

Loads images from a Hugging Face dataset, then adds feature columns with three
registered Functions: a pure-Python struct (``image_info``), OpenCLIP
embeddings and BLIP captions. Three Function columns on one table is the point:
whether a table accepts a second binding is decided by the server, so this
example exercises the ``on_binding_conflict: clone`` fallback
(``<table>__embedding``, ``<table>__caption``) when it refuses.
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.images import caption, embed, info, ingest

_HELP = COMMON_HELP | {
    "num_images": "Number of images to load from Oxford-IIIT Pets.",
    "model_name": "OpenCLIP architecture (blank = ViT-B-32).",
    "pretrained": "OpenCLIP pretrained tag (blank = laion2b_s34b_b79k).",
    "dim": "The model's embedding width (0 = 512, ViT-B-32's). Set it with a model of another width: the Function refuses a mismatch.",
    "model_id": "BLIP checkpoint the Function loads (blank = blip-image-captioning-base).",
    "max_new_tokens": "Caption length cap in tokens (0 = the default, 50).",
    "query_text": (
        "Text query for the search demo via CLIP's text tower (needs the [search] "
        "extra); blank = row-0 image-to-image similarity."
    ),
}

INGEST = Step(
    key="ingest-images",
    title="Ingest images",
    description=(
        "Create the table and stream PNG-encoded images from a Hugging Face "
        "dataset into an `image` (binary) + `image_id`/`label` schema, ready for "
        "the three Function steps."
    ),
    run=ingest.run,
    tables=(ingest.TABLE,),
    params=params_from_signature(
        ingest.run, help=_HELP, bounds={"num_images": (1, None)}
    ),
)

INFO = Step(
    key="image-info",
    title="Image info Function",
    description=(
        "Register a Pillow-only struct Function and expand it into sibling "
        "columns `file_size`, `width`, `height`, `mode` — the fastest Function "
        "refresh to run. Usually the table's first Function column."
    ),
    run=info.run,
    requires="run ingest-images first",
    tables=(ingest.TABLE,),
    params=params_from_signature(info.run, help=_HELP),
)

EMBED = Step(
    key="embed",
    title="OpenCLIP embeddings",
    description=(
        "Register the OpenCLIP ViT-B-32 Function (torch on the worker) and fill "
        "a 512-d `embedding` column, then run a nearest-neighbour demo. If the "
        "table already has a Function column and the server refuses a second "
        "binding, the base columns are cloned to `<table>__embedding` and the "
        "binding lands there."
    ),
    run=embed.run,
    gpu=True,
    requires="run ingest-images first",
    tables=(ingest.TABLE,),
    params=params_from_signature(embed.run, help=_HELP, bounds={"dim": (0, None)}),
)

CAPTION = Step(
    key="caption",
    title="BLIP captions",
    description=(
        "Register the BLIP captioning Function (transformers on the worker) and "
        "fill a `caption` string column — potentially the third Function column "
        "on the table, so it probes the same second-binding behaviour (clone to "
        "`<table>__caption` on refusal)."
    ),
    run=caption.run,
    gpu=True,
    requires="run ingest-images first",
    tables=(ingest.TABLE,),
    params=params_from_signature(
        caption.run, help=_HELP, bounds={"max_new_tokens": (0, None)}
    ),
)

EXAMPLE = Example(
    name="images",
    title="Image feature pipeline",
    description=(
        "Load images from Hugging Face, then enrich them with three registered "
        "Functions: a Pillow struct (`file_size`/`width`/`height`/`mode`), "
        "OpenCLIP embeddings and BLIP captions. Up to three Function columns on "
        "one table, so it probes whether the server accepts a second binding "
        "(and the clone fallback when it does not).\n\n"
        "Start with **Ingest images**, then run any feature step."
    ),
    modality="image",
    steps=(INGEST, INFO, EMBED, CAPTION),
)

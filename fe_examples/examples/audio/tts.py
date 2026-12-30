"""MMS-TTS text-to-speech Function: ``facebook/mms-tts-eng`` via transformers.

Synthesizes speech from a ``text`` column with Meta's MMS-TTS English
checkpoint, a VITS model ``transformers`` loads directly through
``VitsModel``/``VitsTokenizer``. The weights auto-download to the worker's HF
cache on first use — no pre-placed model files and no system binaries.

The output is a variable-length ``list<float32>`` waveform at ``SAMPLE_RATE``
(16 kHz), which is exactly what the Whisper Function expects, so the two chain
with no resampling. LanceDB Functions have no output field metadata, so the
rate is documented here as :data:`SAMPLE_RATE` and asserted
against the loaded model's ``config.sampling_rate``.

A **class Function** (lancedb 0.41): the checkpoint is an *initialization
field* and the model loads once per instance rather than into a module global.

``__call__`` takes a whole ``pa.Array`` but still calls the model **once per
row**. Unlike the embedding and captioning Functions, batching VITS is not free:
a padded batch produces waveforms with trailing padding that has to be trimmed
by predicted length, and getting that wrong corrupts the audio silently rather
than failing. The win here is the per-instance load, not batched inference.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV, resolve_gpu
from fe_examples.core.package_specs import tts_pip
from fe_examples.core.types import float_list, input_schema, nullable_input

MODEL_ID = "facebook/mms-tts-eng"
# Output waveform rate. MMS-TTS English emits 16 kHz, matching Whisper's input
# rate; the body raises at load time if the model disagrees.
SAMPLE_RATE = 16000


class mms_tts:
    """Speech waveforms (floats in [-1, 1] at 16 kHz); ``[]`` for NULL/blank text."""

    def __init__(self, model_id: str = ""):
        self.model_id = model_id or MODEL_ID
        self._tts = None

    def _load(self):
        """The checkpoint, loaded once per instance and reused by every batch."""
        if self._tts is None:
            import torch
            from transformers import VitsModel, VitsTokenizer

            tokenizer = VitsTokenizer.from_pretrained(self.model_id)
            model = VitsModel.from_pretrained(self.model_id)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(device).eval()
            rate = int(model.config.sampling_rate)
            if rate != SAMPLE_RATE:
                # Surface a mismatch loudly: the downstream Whisper stage
                # assumes 16 kHz samples, so a different rate would silently
                # corrupt the transcript.
                raise RuntimeError(
                    f"{self.model_id} emits {rate} Hz, expected {SAMPLE_RATE} Hz "
                    "(downstream Whisper assumes 16 kHz)"
                )
            self._tts = (tokenizer, model, device)
        return self._tts

    def __call__(self, text: pa.Array) -> pa.Array:
        import torch

        rows: list[list[float]] = []
        tokenizer = None
        for value in text:
            raw = value.as_py() if value is not None else None
            if raw is None or not str(raw).strip():
                rows.append([])
                continue
            if tokenizer is None:
                tokenizer, model, device = self._load()
            inputs = tokenizer(text=str(raw), return_tensors="pt").to(device)
            with torch.inference_mode():
                waveform = model(**inputs).waveform[0]
            rows.append(
                [float(x) for x in waveform.detach().to("cpu").float().numpy().tolist()]
            )
        return pa.array(
            rows, type=pa.list_(pa.field("item", pa.float32(), nullable=False))
        )

    def close(self) -> None:
        self._tts = None


def build_mms_tts_udf(cfg: Any, *, gpu: bool | None = None):
    """Package :class:`mms_tts` for registration.

    The output is a non-nullable ``list<item: float32>`` waveform column and the
    input accepts NULL text (→ empty waveform), hence the explicit schemas. The
    checkpoint is an initialization field; see :func:`mms_tts_initialization`.
    """
    return function(
        name=cfg.function("mms_tts"),
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=float_list("audio"),
        pip=tts_pip(),
        env=DEFAULT_WORKER_ENV,
        gpu=resolve_gpu(cfg, gpu),
    )(mms_tts)


def mms_tts_initialization(*, model_id: str = "") -> dict[str, Any]:
    """Initialization values for a binding; empty means :data:`MODEL_ID`."""
    return {"model_id": model_id} if model_id else {}

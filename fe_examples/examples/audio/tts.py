"""MMS-TTS text-to-speech Function: ``facebook/mms-tts-eng`` via transformers.

Synthesizes speech from a ``text`` column with Meta's MMS-TTS English
checkpoint, a VITS model ``transformers`` loads directly through
``VitsModel``/``VitsTokenizer``. The weights auto-download to the worker's HF
cache on first use — no pre-placed model files and no system binaries.

The output is a variable-length ``list<float32>`` waveform at ``SAMPLE_RATE``
(16 kHz), which is exactly what the Whisper Function expects, so the two chain
with no resampling. Geneva recorded the rate as output field metadata
(``sample_rate_hz``); Feature Engineering V2 has no output field metadata, so
the rate is documented here as :data:`SAMPLE_RATE` and asserted against the
loaded model's ``config.sampling_rate``.

The Function is one module-level plain ``def``: every import lives inside the
body, the tokenizer/model/device triple is cached in a module global, and the
only tunable is :data:`MODEL_ID`, which :func:`build_mms_tts_udf` inlines into
the shipped source via ``globals_override``.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import tts_pip
from fe_examples.core.types import float_list, input_schema, nullable_input

MODEL_ID = "facebook/mms-tts-eng"
# Output waveform rate. MMS-TTS English emits 16 kHz, matching Whisper's input
# rate; the body raises at load time if the model disagrees.
SAMPLE_RATE = 16000
_TTS = None


def mms_tts(text: str) -> list[float]:
    """Speech waveform (floats in [-1, 1] at 16 kHz) for ``text``; ``[]`` for NULL/blank."""
    global _TTS
    if text is None or not str(text).strip():
        return []
    import torch

    if _TTS is None:
        from transformers import VitsModel, VitsTokenizer

        tokenizer = VitsTokenizer.from_pretrained(MODEL_ID)
        model = VitsModel.from_pretrained(MODEL_ID)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        rate = int(model.config.sampling_rate)
        if rate != SAMPLE_RATE:
            # Surface a mismatch loudly: the downstream Whisper stage assumes
            # 16 kHz samples, so a different rate would silently corrupt the
            # transcript.
            raise RuntimeError(
                f"{MODEL_ID} emits {rate} Hz, expected {SAMPLE_RATE} Hz "
                "(downstream Whisper assumes 16 kHz)"
            )
        _TTS = (tokenizer, model, device)
    tokenizer, model, device = _TTS
    inputs = tokenizer(text=str(text), return_tensors="pt").to(device)
    with torch.inference_mode():
        waveform = model(**inputs).waveform[0]
    return [float(x) for x in waveform.detach().to("cpu").float().numpy().tolist()]


def build_mms_tts_udf(cfg: Any, *, gpu: bool | None = None, model_id: str = ""):
    """Package :func:`mms_tts` for registration.

    ``model_id`` overrides :data:`MODEL_ID` (any 16 kHz VITS checkpoint). The
    output is a non-nullable ``list<item: float32>`` waveform column and the
    input accepts NULL text (→ empty waveform), hence the explicit schemas.
    """
    overrides: dict[str, object] = {}
    if model_id:
        overrides["MODEL_ID"] = model_id
    return package_udf(
        mms_tts,
        cfg=cfg,
        name="mms_tts",
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=float_list("audio"),
        pip=tts_pip(),
        gpu=gpu,
        globals_override=overrides,
    )

"""Whisper speech-to-text Function over a 16 kHz ``list<float32>`` waveform.

Rewrites the per-chunk logic of Geneva's ``WhisperChunkTranscriber`` as one
module-level plain ``def``: ``transformers.pipeline("automatic-speech-recognition")``
is built once per worker (cached in a module global), fed the raw samples at
:data:`SAMPLE_RATE`, and long inputs are handled by the pipeline's own
``chunk_length_s`` windowing instead of a separate chunking Function.

The default checkpoint is ``openai/whisper-large-v3-turbo``; pass
``--model-id openai/whisper-tiny`` to the transcribe step for a CPU-friendly
run. Any ``transformers`` ASR checkpoint works and auto-downloads on first use.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from fe_examples.core.functions import package_udf
from fe_examples.core.package_specs import whisper_pip
from fe_examples.core.types import input_schema

MODEL_ID = "openai/whisper-large-v3-turbo"
# Input waveform rate: matches the MMS-TTS Function's output.
SAMPLE_RATE = 16000
# Pipeline windowing for inputs longer than Whisper's 30 s receptive field.
CHUNK_LENGTH_S = 30
_ASR = None


def whisper_transcribe(audio: list[float]) -> str:
    """Transcript of a 16 kHz float waveform; ``""`` for NULL/empty input."""
    global _ASR
    if audio is None or len(audio) == 0:
        return ""
    import numpy as np

    if _ASR is None:
        import torch
        from transformers import pipeline

        cuda = torch.cuda.is_available()
        _ASR = pipeline(
            "automatic-speech-recognition",
            model=MODEL_ID,
            device=0 if cuda else -1,
            dtype=torch.float16 if cuda else torch.float32,
            chunk_length_s=CHUNK_LENGTH_S,
        )
    result = _ASR(
        {"raw": np.asarray(audio, dtype=np.float32), "sampling_rate": SAMPLE_RATE}
    )
    text = result.get("text") if isinstance(result, dict) else None
    return str(text or "").strip()


def build_whisper_udf(cfg: Any, *, gpu: bool | None = None, model_id: str = ""):
    """Package :func:`whisper_transcribe` for registration.

    ``model_id`` overrides :data:`MODEL_ID`. The input is a nullable
    ``list<item: float32>`` (a NULL waveform → empty transcript) and the output a
    non-nullable string; ``list<float32>`` cannot be spelled as a type hint
    (hints infer ``float64``), hence the explicit schemas.
    """
    overrides: dict[str, object] = {}
    if model_id:
        overrides["MODEL_ID"] = model_id
    return package_udf(
        whisper_transcribe,
        cfg=cfg,
        name="whisper_transcribe",
        input_schema=input_schema(
            pa.field(
                "audio",
                pa.list_(pa.field("item", pa.float32(), nullable=False)),
                nullable=True,
            )
        ),
        output_schema=pa.field("transcript", pa.string(), nullable=False),
        pip=whisper_pip(),
        gpu=gpu,
        globals_override=overrides,
    )

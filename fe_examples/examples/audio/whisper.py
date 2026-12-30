"""Whisper speech-to-text Function over a 16 kHz ``list<float32>`` waveform.

``transformers.pipeline("automatic-speech-recognition")`` is built once per
instance, fed the raw samples at :data:`SAMPLE_RATE`, and long inputs are
handled by the pipeline's own ``chunk_length_s`` windowing instead of a
separate chunking Function.

A **class Function** (lancedb 0.41): the checkpoint is an *initialization
field*, so ``--model-id openai/whisper-tiny`` for a CPU-friendly run no longer
forks a new Function version — it is a constant of that binding. ``__call__``
hands the pipeline the whole batch at once, which is the form it is built for.

The default checkpoint is ``openai/whisper-large-v3-turbo``; any
``transformers`` ASR checkpoint works and auto-downloads on first use.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV, resolve_gpu
from fe_examples.core.package_specs import whisper_pip
from fe_examples.core.types import input_schema

MODEL_ID = "openai/whisper-large-v3-turbo"
# Input waveform rate: matches the MMS-TTS Function's output.
SAMPLE_RATE = 16000
# Pipeline windowing for inputs longer than Whisper's 30 s receptive field.
CHUNK_LENGTH_S = 30


class whisper_transcribe:
    """Transcripts of 16 kHz float waveforms; ``""`` for NULL/empty input."""

    def __init__(self, model_id: str = "", chunk_length_s: int = 0):
        self.model_id = model_id or MODEL_ID
        self.chunk_length_s = int(chunk_length_s) or CHUNK_LENGTH_S
        self._asr = None

    def _load(self):
        """The pipeline, built once per instance and reused by every batch."""
        if self._asr is None:
            import torch
            from transformers import pipeline

            cuda = torch.cuda.is_available()
            self._asr = pipeline(
                "automatic-speech-recognition",
                model=self.model_id,
                device=0 if cuda else -1,
                dtype=torch.float16 if cuda else torch.float32,
                chunk_length_s=self.chunk_length_s,
            )
        return self._asr

    def __call__(self, audio: pa.Array) -> pa.Array:
        import numpy as np

        rows = [""] * len(audio)
        payload = []
        targets = []
        for position, value in enumerate(audio):
            raw = value.as_py() if value is not None else None
            if raw is None or len(raw) == 0:
                continue
            payload.append(
                {
                    "raw": np.asarray(raw, dtype=np.float32),
                    "sampling_rate": SAMPLE_RATE,
                }
            )
            targets.append(position)
        if payload:
            results = self._load()(payload)
            if isinstance(results, dict):
                results = [results]
            for position, result in zip(targets, results, strict=True):
                text = result.get("text") if isinstance(result, dict) else None
                rows[position] = str(text or "").strip()
        return pa.array(rows, type=pa.string())

    def close(self) -> None:
        self._asr = None


def build_whisper_udf(cfg: Any, *, gpu: bool | None = None):
    """Package :class:`whisper_transcribe` for registration.

    The input is a nullable ``list<item: float32>`` (a NULL waveform → empty
    transcript) and the output a non-nullable string; ``list<float32>`` cannot
    be spelled as a type hint (hints infer ``float64``), hence the explicit
    schemas. The checkpoint is an initialization field; see
    :func:`whisper_initialization`.
    """
    return function(
        name=cfg.function("whisper_transcribe"),
        input_schema=input_schema(
            pa.field(
                "audio",
                pa.list_(pa.field("item", pa.float32(), nullable=False)),
                nullable=True,
            )
        ),
        output_schema=pa.field("transcript", pa.string(), nullable=False),
        pip=whisper_pip(),
        env=DEFAULT_WORKER_ENV,
        gpu=resolve_gpu(cfg, gpu),
    )(whisper_transcribe)


def whisper_initialization(
    *, model_id: str = "", chunk_length_s: int = 0
) -> dict[str, Any]:
    """Initialization values for a binding; empty means the module defaults."""
    values: dict[str, Any] = {}
    if model_id:
        values["model_id"] = model_id
    if chunk_length_s:
        values["chunk_length_s"] = int(chunk_length_s)
    return values

"""Packaging tests for the audio Functions (MMS-TTS and Whisper).

No cluster and no torch: the bodies' NULL/empty early returns are called
directly, and the packaged ``registration_request`` is inspected for the
schemas, runtime and pip list a worker would receive.
"""

from __future__ import annotations

import base64
import sys

import pytest

from fe_examples.core.config import Config
from fe_examples.examples.audio import EXAMPLE, ingest, tts, whisper
from fe_examples.examples.audio.tts import build_mms_tts_udf, mms_tts
from fe_examples.examples.audio.whisper import build_whisper_udf, whisper_transcribe


def _source(udf_def) -> str:
    return base64.b64decode(udf_def.registration_request.artifact.content.data).decode()


# --- bodies (early returns only; the model paths need torch + weights) --------


def test_mms_tts_null_and_blank_return_empty_without_torch():
    assert mms_tts(None) == []
    assert mms_tts("") == []
    assert mms_tts("   ") == []
    assert "torch" not in sys.modules


def test_whisper_null_and_empty_return_empty_string_without_torch():
    assert whisper_transcribe(None) == ""
    assert whisper_transcribe([]) == ""
    assert "torch" not in sys.modules


def test_tts_and_whisper_agree_on_sample_rate():
    assert tts.SAMPLE_RATE == whisper.SAMPLE_RATE == 16000


# --- mms_tts packaging --------------------------------------------------------


def test_mms_tts_signature_and_runtime(cfg: Config):
    rr = build_mms_tts_udf(cfg).registration_request
    assert rr.name == "fe_examples.mms_tts"
    assert [(p.name, p.arrow_type, p.nullable) for p in rr.signature.inputs] == [
        ("text", "utf8", True)
    ]
    assert rr.signature.output.kind == "scalar"
    assert rr.signature.output.arrow_type == "list<float32>"
    assert rr.signature.output.nullable is False
    assert rr.runtime.python_version == "3.12"
    assert rr.runtime.kind == "python"
    assert rr.runtime.gpu is None
    packages = rr.runtime.environment.packages
    assert rr.runtime.environment.kind == "pip"
    assert any(p.startswith("torch==") for p in packages)
    assert any(p.startswith("transformers==") for p in packages)
    assert rr.runtime.env["HF_HOME"] == "/tmp/hf_cache"


def test_mms_tts_gpu_marker_flips_runtime_kind(cfg: Config):
    rr = build_mms_tts_udf(cfg, gpu=True).registration_request
    assert rr.runtime.kind == "python_v2"
    assert rr.runtime.gpu is True


def test_mms_tts_artifact_inlines_constants_and_cache(cfg: Config):
    src = _source(build_mms_tts_udf(cfg))
    assert "MODEL_ID = 'facebook/mms-tts-eng'" in src
    assert "SAMPLE_RATE = 16000" in src
    assert "_TTS = None" in src
    assert "from fe_examples" not in src
    compile(src, "<mms_tts>", "exec")


def test_mms_tts_model_id_override_is_inlined_and_restored(cfg: Config):
    src = _source(build_mms_tts_udf(cfg, model_id="facebook/mms-tts-deu"))
    assert "MODEL_ID = 'facebook/mms-tts-deu'" in src
    assert tts.MODEL_ID == "facebook/mms-tts-eng"


def test_mms_tts_artifact_early_return_runs_in_fresh_namespace(cfg: Config):
    ns: dict = {}
    exec(_source(build_mms_tts_udf(cfg)), ns)
    assert ns["mms_tts"](None) == []
    assert ns["_TTS"] is None


# --- whisper_transcribe packaging ---------------------------------------------


def test_whisper_signature_and_runtime(cfg: Config):
    rr = build_whisper_udf(cfg).registration_request
    assert rr.name == "fe_examples.whisper_transcribe"
    assert [(p.name, p.arrow_type, p.nullable) for p in rr.signature.inputs] == [
        ("audio", "list<float32>", True)
    ]
    assert rr.signature.output.kind == "scalar"
    assert rr.signature.output.arrow_type == "utf8"
    assert rr.signature.output.nullable is False
    assert rr.runtime.python_version == "3.12"
    assert rr.runtime.kind == "python"
    packages = rr.runtime.environment.packages
    assert any(p.startswith("torch==") for p in packages)
    assert any(p.startswith("transformers==") for p in packages)
    assert any(p.startswith("numpy==") for p in packages)


def test_whisper_gpu_marker_flips_runtime_kind(cfg: Config):
    rr = build_whisper_udf(cfg, gpu=True).registration_request
    assert rr.runtime.kind == "python_v2"
    assert rr.runtime.gpu is True


def test_whisper_artifact_inlines_constants_and_cache(cfg: Config):
    src = _source(build_whisper_udf(cfg))
    assert "MODEL_ID = 'openai/whisper-large-v3-turbo'" in src
    assert "SAMPLE_RATE = 16000" in src
    assert "CHUNK_LENGTH_S = 30" in src
    assert "_ASR = None" in src
    ns: dict = {}
    exec(src, ns)
    assert ns["whisper_transcribe"]([]) == ""


def test_whisper_model_id_override_is_inlined_and_restored(cfg: Config):
    src = _source(build_whisper_udf(cfg, model_id="openai/whisper-tiny"))
    assert "MODEL_ID = 'openai/whisper-tiny'" in src
    assert whisper.MODEL_ID == "openai/whisper-large-v3-turbo"


def test_tts_output_matches_whisper_input_type(cfg: Config):
    """The synthesize output column must be bindable as the Whisper input."""
    tts_out = build_mms_tts_udf(cfg).registration_request.signature.output
    whisper_in = build_whisper_udf(cfg).registration_request.signature.inputs[0]
    assert tts_out.arrow_type == whisper_in.arrow_type == "list<float32>"


# --- ingest + spec --------------------------------------------------------------


def test_ingest_prompts_do_not_mention_geneva():
    batch = ingest.prompt_batch()
    assert batch.num_rows == 5
    assert batch.column("id").to_pylist() == [f"prompt-{i}" for i in range(5)]
    assert all("geneva" not in t.lower() for t in batch.column("text").to_pylist())
    assert any("lancedb" in t.lower() for t in batch.column("text").to_pylist())


def test_example_spec_steps_and_gpu_flags():
    assert EXAMPLE.name == "audio"
    assert EXAMPLE.modality == "audio"
    assert [s.key for s in EXAMPLE.steps] == [
        "ingest-audio",
        "synthesize-audio",
        "snapshot-audio",
        "transcribe-audio",
        "export-audio",
    ]
    assert EXAMPLE.step("synthesize-audio").gpu is True
    assert EXAMPLE.step("transcribe-audio").gpu is True
    assert EXAMPLE.step("snapshot-audio").gpu is False
    transcribe = EXAMPLE.step("transcribe-audio")
    names = {p.name: p for p in transcribe.params}
    assert names["table_name"].default == "audio_wav"
    assert names["snapshot"].type is bool and names["snapshot"].default is True
    export = EXAMPLE.step("export-audio")
    limit = next(p for p in export.params if p.name == "limit")
    assert limit.min == 0 and limit.default == 0


@pytest.mark.parametrize("key", ["ingest-audio", "export-audio"])
def test_client_only_steps_have_no_gpu_flag(key: str):
    assert EXAMPLE.step(key).gpu is False

"""Packaging tests for the audio Functions (MMS-TTS and Whisper).

No cluster and no model weights: the batch bodies are driven with the
checkpoint stubbed, and the packaged ``registration_request`` is inspected for
the schemas, runtime and pip list a worker would receive.
"""

from __future__ import annotations

import base64

import pyarrow as pa
import pytest

from fe_examples.core.config import Config
from fe_examples.examples.audio import EXAMPLE, ingest, tts, whisper
from fe_examples.examples.audio.tts import build_mms_tts_udf, mms_tts
from fe_examples.examples.audio.whisper import build_whisper_udf, whisper_transcribe


def _source(udf_def) -> str:
    return base64.b64decode(udf_def.registration_request.artifact.content.data).decode()


# --- bodies (early returns only; the model paths need torch + weights) --------


def test_mms_tts_blank_rows_need_no_model(cfg: Config):
    # Every row is NULL or blank, so _load() is never reached: no torch import,
    # no weights, and the output is still a well-typed waveform array.
    fn = mms_tts()
    out = fn(pa.array([None, "", "   "], type=pa.string()))
    assert out.type == pa.list_(pa.field("item", pa.float32(), nullable=False))
    # `_tts is None` is the assertion that matters: the model was never
    # loaded. (A session-wide "torch not in sys.modules" check would be
    # flaky now that the CLIP batch test imports torch.)
    assert out.to_pylist() == [[], [], []]
    assert fn._tts is None


def test_whisper_empty_rows_need_no_model(cfg: Config):
    fn = whisper_transcribe()
    out = fn(pa.array([None, []], type=pa.list_(pa.float32())))
    assert out.type == pa.string()
    assert out.to_pylist() == ["", ""]
    assert fn._asr is None


def test_whisper_batch_sends_one_call_and_keeps_row_order():
    seen = {}

    def fake_pipeline(payload):
        seen["n"] = len(payload)
        return [{"text": f"  said {i}  "} for i in range(len(payload))]

    fn = whisper_transcribe(model_id="stub")
    fn._asr = fake_pipeline
    out = fn(pa.array([[0.1, 0.2], None, [], [0.3]], type=pa.list_(pa.float32())))
    assert seen["n"] == 2, "only the non-empty rows reach the pipeline"
    assert out.to_pylist() == ["said 0", "", "", "said 1"]
    fn.close()
    assert fn._asr is None


# --- mms_tts packaging --------------------------------------------------------


def test_mms_tts_signature_and_runtime(cfg: Config):
    rr = build_mms_tts_udf(cfg).registration_request
    assert rr.name == "mms_tts"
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
    assert rr.runtime.env["HF_HOME"] == "/run/lance/work/hf_cache"


def test_mms_tts_gpu_marker_flips_runtime_kind(cfg: Config):
    rr = build_mms_tts_udf(cfg, gpu=True).registration_request
    assert rr.runtime.kind == "python_v2"
    assert rr.runtime.gpu is True


def test_mms_tts_artifact_ships_the_class(cfg: Config):
    src = _source(build_mms_tts_udf(cfg))
    assert "MODEL_ID = 'facebook/mms-tts-eng'" in src
    assert "SAMPLE_RATE = 16000" in src
    assert "class mms_tts:" in src
    assert "_TTS = None" not in src  # the module-global cache is gone
    assert "from fe_examples" not in src
    compile(src, "<mms_tts>", "exec")


def test_mms_tts_model_id_is_an_initialization_field(cfg: Config):
    fields = {
        f.name: f
        for f in build_mms_tts_udf(cfg).registration_request.signature.initialization
    }
    assert set(fields) == {"model_id"}
    assert fields["model_id"].nullable is True
    assert tts.mms_tts_initialization() == {}
    assert tts.mms_tts_initialization(model_id="facebook/mms-tts-deu") == {
        "model_id": "facebook/mms-tts-deu"
    }
    assert tts.MODEL_ID == "facebook/mms-tts-eng"


def test_mms_tts_artifact_blank_rows_run_in_a_fresh_namespace(cfg: Config):
    ns: dict = {}
    exec(_source(build_mms_tts_udf(cfg)), ns)
    out = ns["mms_tts"]()(pa.array([None, "  "], type=pa.string()))
    assert out.to_pylist() == [[], []]


# --- whisper_transcribe packaging ---------------------------------------------


def test_whisper_signature_and_runtime(cfg: Config):
    rr = build_whisper_udf(cfg).registration_request
    assert rr.name == "whisper_transcribe"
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


def test_whisper_artifact_ships_the_class(cfg: Config):
    src = _source(build_whisper_udf(cfg))
    assert "MODEL_ID = 'openai/whisper-large-v3-turbo'" in src
    assert "SAMPLE_RATE = 16000" in src
    assert "CHUNK_LENGTH_S = 30" in src
    assert "class whisper_transcribe:" in src
    assert "_ASR = None" not in src
    ns: dict = {}
    exec(src, ns)
    out = ns["whisper_transcribe"]()(pa.array([[]], type=pa.list_(pa.float32())))
    assert out.to_pylist() == [""]


def test_whisper_model_id_is_an_initialization_field(cfg: Config):
    fields = {
        f.name: f
        for f in build_whisper_udf(cfg).registration_request.signature.initialization
    }
    assert set(fields) == {"model_id", "chunk_length_s"}
    assert whisper.whisper_initialization(model_id="openai/whisper-tiny") == {
        "model_id": "openai/whisper-tiny"
    }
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
    assert set(names) == {"model_id", "snapshot"}
    assert transcribe.tables == ("audio", "audio_wav")
    assert names["snapshot"].type is bool and names["snapshot"].default is True
    export = EXAMPLE.step("export-audio")
    limit = next(p for p in export.params if p.name == "limit")
    assert limit.min == 0 and limit.default == 0


@pytest.mark.parametrize("key", ["ingest-audio", "export-audio"])
def test_client_only_steps_have_no_gpu_flag(key: str):
    assert EXAMPLE.step(key).gpu is False


def test_mms_tts_batch_synthesizes_only_non_blank_rows():
    """The real batch path with the checkpoint stubbed."""
    torch = pytest.importorskip("torch")

    class Movable(dict):
        def to(self, _device):
            return self

    class FakeTokenizer:
        def __call__(self, text, return_tensors=None):
            self.last = text
            return Movable({"input_ids": torch.zeros(1, 3, dtype=torch.long)})

    class FakeModel:
        def __call__(self, **kwargs):
            class Out:
                waveform = torch.ones(1, 4)

            return Out()

    fn = mms_tts(model_id="stub")
    fn._tts = (FakeTokenizer(), FakeModel(), "cpu")
    out = fn(pa.array(["hello", None, "  ", "world"], type=pa.string()))

    assert out.type == pa.list_(pa.field("item", pa.float32(), nullable=False))
    rows = out.to_pylist()
    assert rows[1] == [] and rows[2] == []  # NULL/blank synthesize nothing
    assert rows[0] == [1.0] * 4 and rows[3] == [1.0] * 4
    fn.close()
    assert fn._tts is None

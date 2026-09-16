"""Image Functions: bodies called directly, packaging metadata, artifact exec."""

from __future__ import annotations

import base64

import pytest

from fe_examples.core.functions import describe_udf
from fe_examples.core.package_specs import blip_pip, clip_pip, imageinfo_pip
from fe_examples.examples import images
from fe_examples.examples._shared import blip, clip
from fe_examples.examples.images import imageinfo
from fe_examples.examples.images.embed import similarity_demo
from tests._fakes import FakeTable


def _artifact_source(udf_def) -> str:
    return base64.b64decode(udf_def.registration_request.artifact.content.data).decode()


# --- image_info body ----------------------------------------------------------


def test_image_info_reads_dimensions_and_mode(make_png_bytes) -> None:
    png = make_png_bytes(64, 48)
    out = imageinfo.image_info(png)
    assert out == {"file_size": len(png), "width": 64, "height": 48, "mode": "RGB"}
    assert tuple(out) == imageinfo.INFO_FIELDS


def test_image_info_null_and_undecodable_are_neutral() -> None:
    assert imageinfo.image_info(None) == {
        "file_size": 0,
        "width": 0,
        "height": 0,
        "mode": "",
    }
    junk = imageinfo.image_info(b"junk")
    assert junk == {"file_size": 4, "width": 0, "height": 0, "mode": ""}


# --- image_info packaging -----------------------------------------------------


def test_image_info_udf_signature_and_runtime(cfg) -> None:
    d = imageinfo.build_image_info_udf(cfg)
    rr = d.registration_request
    assert rr.name == "fe_examples.image_info"
    assert rr.runtime.python_version == "3.12"
    assert rr.runtime.kind == "python" and rr.runtime.gpu is None
    (inp,) = rr.signature.inputs
    assert (inp.name, inp.arrow_type, inp.nullable) == ("image", "binary", True)
    out = rr.signature.output
    assert out.kind == "named_struct"
    assert [f.name for f in out.fields] == list(imageinfo.INFO_FIELDS)
    assert [f.arrow_type for f in out.fields] == ["int64", "int32", "int32", "utf8"]
    assert all(f.nullable is False for f in out.fields)
    assert list(rr.runtime.environment.packages) == sorted(imageinfo_pip())
    assert "image_info(image: binary?) -> struct{" in describe_udf(d)


def test_image_info_artifact_runs_standalone(cfg, make_png_bytes) -> None:
    d = imageinfo.build_image_info_udf(cfg)
    rr = d.registration_request
    ns: dict = {}
    exec(_artifact_source(d), ns)
    fn = ns[rr.artifact.entrypoint]
    png = make_png_bytes(10, 7)
    assert fn(png) == {"file_size": len(png), "width": 10, "height": 7, "mode": "RGB"}
    assert fn(None)["width"] == 0
    assert fn(b"nope")["file_size"] == 4


# --- CLIP ---------------------------------------------------------------------


def test_clip_udf_vector_output_and_pins(cfg) -> None:
    d = clip.build_clip_udf(cfg)
    rr = d.registration_request
    assert rr.name == "fe_examples.clip_image_embedding"
    (inp,) = rr.signature.inputs
    assert (inp.arrow_type, inp.nullable) == ("binary", True)
    out = rr.signature.output
    assert out.kind == "scalar"
    assert out.arrow_type == f"fixed_size_list<float32, {clip.DIM}>"
    assert out.nullable is False
    assert rr.runtime.python_version == "3.12"
    packages = list(rr.runtime.environment.packages)
    assert packages == sorted(clip_pip())
    assert any(p.startswith("open-clip-torch==") for p in packages)
    assert any(p.startswith("torch==") for p in packages)


def test_clip_gpu_marker_flips_runtime_kind(cfg) -> None:
    assert clip.build_clip_udf(cfg).registration_request.runtime.kind == "python"
    rr = clip.build_clip_udf(cfg, gpu=True).registration_request
    assert rr.runtime.kind == "python_v2" and rr.runtime.gpu is True


def test_clip_globals_override_inlined_then_restored(cfg) -> None:
    d = clip.build_clip_udf(
        cfg, model_name="ViT-L-14", pretrained="laion2b_s32b_b82k", dim=768
    )
    src = _artifact_source(d)
    assert "CLIP_MODEL = 'ViT-L-14'" in src
    assert "CLIP_PRETRAINED = 'laion2b_s32b_b82k'" in src
    assert "DIM = 768" in src
    assert d.registration_request.signature.output.arrow_type == (
        "fixed_size_list<float32, 768>"
    )
    # Module constants are restored for local callers.
    assert clip.CLIP_MODEL == "ViT-B-32"
    assert clip.CLIP_PRETRAINED == "laion2b_s34b_b79k"
    assert clip.DIM == 512
    assert clip._CLIP is None


def test_clip_artifact_compiles_with_model_cache(cfg) -> None:
    src = _artifact_source(clip.build_clip_udf(cfg))
    compile(src, "<clip>", "exec")
    assert "_CLIP = None" in src
    assert "global _CLIP" in src
    assert "def clip_image_embedding(image: bytes) -> list[float]:" in src
    # Nothing from this package may be imported on the worker.
    assert "fe_examples" not in src


def test_clip_null_short_circuits_before_model_load() -> None:
    assert clip.clip_image_embedding(None) == [0.0] * clip.DIM
    assert clip._CLIP is None


# --- BLIP ---------------------------------------------------------------------


def test_blip_udf_scalar_string_output(cfg) -> None:
    d = blip.build_blip_udf(cfg)
    rr = d.registration_request
    assert rr.name == "fe_examples.blip_caption"
    (inp,) = rr.signature.inputs
    assert (inp.name, inp.arrow_type, inp.nullable) == ("image", "binary", True)
    out = rr.signature.output
    assert (out.kind, out.arrow_type, out.nullable) == ("scalar", "utf8", False)
    assert rr.runtime.python_version == "3.12"
    packages = list(rr.runtime.environment.packages)
    assert packages == sorted(blip_pip())
    assert any(p.startswith("transformers==") for p in packages)


def test_blip_gpu_and_overrides(cfg) -> None:
    d = blip.build_blip_udf(cfg, gpu=True, model_id="Salesforce/x", max_new_tokens=20)
    rr = d.registration_request
    assert rr.runtime.kind == "python_v2" and rr.runtime.gpu is True
    src = _artifact_source(d)
    assert "BLIP_MODEL_ID = 'Salesforce/x'" in src
    assert "MAX_NEW_TOKENS = 20" in src
    assert blip.BLIP_MODEL_ID == "Salesforce/blip-image-captioning-base"
    assert blip.MAX_NEW_TOKENS == 50


def test_blip_artifact_compiles_with_model_cache(cfg) -> None:
    src = _artifact_source(blip.build_blip_udf(cfg))
    compile(src, "<blip>", "exec")
    assert "_BLIP = None" in src
    assert "global _BLIP" in src
    assert "fe_examples" not in src


def test_blip_null_short_circuits_before_model_load() -> None:
    assert blip.blip_caption(None) == ""
    assert blip._BLIP is None


# --- spec + demo --------------------------------------------------------------


def test_images_example_spec() -> None:
    ex = images.EXAMPLE
    assert ex.name == "images" and ex.modality == "image"
    assert [s.key for s in ex.steps] == [
        "ingest-images",
        "image-info",
        "embed",
        "caption",
    ]
    assert ex.step("embed").gpu and ex.step("caption").gpu
    assert not ex.step("image-info").gpu
    for key in ("image-info", "embed", "caption"):
        assert ex.step(key).requires == "run ingest-images first"
    names = {p.name for p in ex.step("embed").params}
    assert {"model_name", "pretrained", "dim", "query_text", "search_demo"} <= names
    assert {p.name for p in ex.step("ingest-images").params} >= {
        "num_images",
        "hf_dataset",
        "hf_split",
    }


def _images_table(n: int = 3) -> FakeTable:
    rows = [
        {"image_id": i, "label": f"pet-{i}", "embedding": [float(i)] * 4}
        for i in range(n)
    ]
    return FakeTable("fe_examples_images", rows)


def test_similarity_demo_uses_row_zero_vector() -> None:
    hits = similarity_demo(_images_table(), vector_column="embedding")
    assert hits and set(hits[0]) >= {"image_id", "label"}


def test_similarity_demo_falls_back_when_search_extra_missing(monkeypatch) -> None:
    from fe_examples.examples.images import embed as embed_mod

    def _boom(*_a, **_k):
        raise ImportError("no open_clip")

    monkeypatch.setattr(embed_mod, "encode_text_query", _boom)
    hits = similarity_demo(
        _images_table(), vector_column="embedding", query_text="a golden retriever"
    )
    assert hits


def test_similarity_demo_skips_without_seed_vector() -> None:
    table = FakeTable("fe_examples_images", [{"image_id": 0, "label": "x"}])
    assert similarity_demo(table, vector_column="embedding") == []


@pytest.mark.parametrize("bad", [b"", b"\x89PNG\r\n\x1a\n"])
def test_image_info_truncated_png(bad: bytes) -> None:
    out = imageinfo.image_info(bad)
    assert out["file_size"] == len(bad) and out["width"] == 0

"""Image Functions: bodies called directly, packaging metadata, artifact exec."""

from __future__ import annotations

import base64

import pyarrow as pa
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
    assert rr.name == "image_info"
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


class _Movable(dict):
    """A processor output that answers ``.to(device)`` the way transformers' does."""

    def to(self, _device):
        return self


# --- CLIP ---------------------------------------------------------------------


def test_clip_udf_vector_output_and_pins(cfg) -> None:
    d = clip.build_clip_udf(cfg)
    rr = d.registration_request
    assert rr.name == "clip_image_embedding"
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


def test_clip_dim_override_inlined_then_restored(cfg) -> None:
    d = clip.build_clip_udf(cfg, dim=768)
    src = _artifact_source(d)
    assert "DIM = 768" in src
    assert d.registration_request.signature.output.arrow_type == (
        "fixed_size_list<float32, 768>"
    )
    # The module constant is restored for local callers.
    assert clip.DIM == 512


def test_clip_checkpoint_is_an_initialization_field_not_a_new_version(cfg) -> None:
    # The checkpoint is a constant of the *binding*, so changing it must not
    # change the Function version the way an output-schema change does.
    default = clip.build_clip_udf(cfg)
    fields = {f.name: f for f in default.registration_request.signature.initialization}
    assert set(fields) == {"model_name", "pretrained"}
    # Both carry defaults, so both are nullable (omittable at bind time).
    assert all(f.nullable for f in fields.values())
    assert clip.clip_initialization() == {}
    assert clip.clip_initialization(model_name="ViT-L-14") == {"model_name": "ViT-L-14"}
    assert clip.clip_initialization(pretrained="p") == {"pretrained": "p"}


def test_clip_artifact_ships_the_class_not_a_module_cache(cfg) -> None:
    src = _artifact_source(clip.build_clip_udf(cfg))
    compile(src, "<clip>", "exec")
    assert "class clip_image_embedding:" in src
    assert "def __init__(self, model_name: str='', pretrained: str='')" in src
    assert "def close(self)" in src
    # The module-global cache is gone: state lives on the instance.
    assert "global _CLIP" not in src
    # Nothing from this package may be imported on the worker.
    assert "fe_examples" not in src


def test_clip_batch_handles_nulls_and_undecodable_bytes(png_bytes) -> None:
    # The real batch path, with the checkpoint stubbed: no weights needed, but
    # every line that assembles the output array is exercised.
    torch = pytest.importorskip("torch")

    class FakeModel:
        def encode_image(self, batch):
            return torch.ones(batch.shape[0], clip.DIM)

    fn = clip.clip_image_embedding(model_name="stub", pretrained="stub")
    fn._clip = (FakeModel(), lambda img: torch.zeros(3, 224, 224), "cpu")

    out = fn(pa.array([png_bytes, None, b"not an image", png_bytes], type=pa.binary()))
    assert out.type == pa.list_(
        pa.field("item", pa.float32(), nullable=False), clip.DIM
    )
    rows = out.to_pylist()
    assert len(rows) == 4
    assert abs(sum(x * x for x in rows[0]) ** 0.5 - 1.0) < 1e-5  # L2-normalized
    assert set(rows[1]) == {0.0}  # NULL -> zeros
    assert set(rows[2]) == {0.0}  # undecodable -> zeros
    assert set(rows[3]) != {0.0}
    fn.close()
    assert fn._clip is None


# --- BLIP ---------------------------------------------------------------------


def test_blip_udf_scalar_string_output(cfg) -> None:
    d = blip.build_blip_udf(cfg)
    rr = d.registration_request
    assert rr.name == "blip_caption"
    (inp,) = rr.signature.inputs
    assert (inp.name, inp.arrow_type, inp.nullable) == ("image", "binary", True)
    out = rr.signature.output
    assert (out.kind, out.arrow_type, out.nullable) == ("scalar", "utf8", False)
    assert rr.runtime.python_version == "3.12"
    packages = list(rr.runtime.environment.packages)
    assert packages == sorted(blip_pip())
    assert any(p.startswith("transformers==") for p in packages)


def test_blip_gpu_marker(cfg) -> None:
    rr = blip.build_blip_udf(cfg, gpu=True).registration_request
    assert rr.runtime.kind == "python_v2" and rr.runtime.gpu is True


def test_blip_checkpoint_and_token_budget_are_initialization_fields(cfg) -> None:
    fields = {
        f.name: f
        for f in blip.build_blip_udf(cfg).registration_request.signature.initialization
    }
    assert set(fields) == {"model_id", "max_new_tokens"}
    assert fields["max_new_tokens"].arrow_type == "int64"
    assert blip.blip_initialization() == {}
    assert blip.blip_initialization(model_id="Salesforce/x", max_new_tokens=20) == {
        "model_id": "Salesforce/x",
        "max_new_tokens": 20,
    }
    # The module constants stay put: they are only the defaults now.
    assert blip.BLIP_MODEL_ID == "Salesforce/blip-image-captioning-base"
    assert blip.MAX_NEW_TOKENS == 50


def test_blip_artifact_ships_the_class(cfg) -> None:
    src = _artifact_source(blip.build_blip_udf(cfg))
    compile(src, "<blip>", "exec")
    assert "class blip_caption:" in src
    assert "global _BLIP" not in src
    assert "fe_examples" not in src


def test_blip_batch_captions_only_decodable_rows(png_bytes) -> None:
    class FakeProcessor:
        def __call__(self, images, return_tensors=None):
            self.seen = len(images)
            return _Movable({"pixel_values": list(range(len(images)))})

        def batch_decode(self, ids, skip_special_tokens=True):
            return [f"  caption {i}  " for i in range(len(ids))]

    class FakeModel:
        def generate(self, **kwargs):
            return list(range((kwargs["pixel_values"] and 2) or 2))

    fn = blip.blip_caption(model_id="stub")
    fn._blip = (FakeProcessor(), FakeModel(), "cpu")
    out = fn(pa.array([png_bytes, None, b"nope", png_bytes], type=pa.binary()))
    assert out.type == pa.string()
    rows = out.to_pylist()
    assert rows[1] == "" and rows[2] == ""  # NULL and undecodable
    assert rows[0] == "caption 0" and rows[3] == "caption 1"  # stripped, in order
    fn.close()
    assert fn._blip is None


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
    assert [p.name for p in ex.step("ingest-images").params] == ["num_images"]
    assert {s.tables for s in ex.steps} == {("images",)}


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


def test_similarity_demo_seeds_from_a_filled_row(caplog) -> None:
    table = _images_table()
    table.rows[0]["embedding"] = None  # a failed or partial refresh
    caplog.set_level("INFO", logger="fe_examples")
    hits = similarity_demo(table, vector_column="embedding")
    assert hits and "image_id=1's own vector" in caplog.text
    assert table.wheres[0] == "embedding IS NOT NULL"


@pytest.mark.parametrize("bad", [b"", b"\x89PNG\r\n\x1a\n"])
def test_image_info_truncated_png(bad: bytes) -> None:
    out = imageinfo.image_info(bad)
    assert out["file_size"] == len(bad) and out["width"] == 0

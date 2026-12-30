"""The Functions page's catalog views: metadata and signature tables, local source."""

from __future__ import annotations

import base64

from fe_examples.app import catalog
from fe_examples.core.secrets import openai_secret
from fe_examples.examples.images.imageinfo import build_image_info_udf
from fe_examples.examples.openai_api.embedding import build_openai_embedding_udf
from tests._fakes import fake_config, fake_function_version, function_version_from


def _fields(rows: list[dict[str, str]]) -> dict[str, str]:
    return {r["Field"]: r["Value"] for r in rows}


def test_metadata_of_a_hand_built_version_skips_what_it_lacks():
    fv = fake_function_version("text_stats", "2", metadata={"owner": "fe"})
    meta = _fields(catalog.function_metadata(fv))
    assert meta["Name"] == "text_stats"
    assert meta["Version"] == "2"
    assert meta["Namespace"] == "fe_examples"
    assert meta["State"] == "active"
    assert meta["Created (UTC)"] == "2026-01-01 00:00:00"
    assert meta["metadata.owner"] == "fe"
    # Unset runtime settings are left out rather than shown as "None".
    assert "Batch size" not in meta
    assert all(v not in ("None", "", "-") for v in meta.values())


def test_metadata_reads_the_image_descriptor_and_secrets():
    cfg = fake_config()
    udf = build_openai_embedding_udf(cfg)
    fv = function_version_from(
        udf,
        version="3",
        namespace_path=("fe_examples",),
        secret_bindings=tuple(udf.bind_secrets([openai_secret(cfg)]).secret_bindings),
    )
    fv = fv.model_copy(
        update={
            "batch_size": 64,
            "image": fv.image.model_copy(
                update={
                    "descriptor": {
                        "entrypoint": "lance_source:create",
                        "interface": {"type": "lance.scalar", "version": 1},
                        "python": {
                            "version": "3.12.15",
                            "implementation": "cpython",
                            "abi_tag": "cp312",
                        },
                        "requires": {
                            "capabilities": [{"type": "lance.cuda", "device_count": 1}],
                            "kernel_min": "5.15.0",
                        },
                        "behavior": {"result_stability": "per_call"},
                    }
                }
            ),
        }
    )
    meta = _fields(catalog.function_metadata(fv))
    assert meta["Image"].endswith("(built from source)")
    assert meta["Python"] == "3.12.15 cpython (cp312)"
    assert meta["Entrypoint"] == "lance_source:create"
    assert meta["Interface"] == "lance.scalar v1"
    assert meta["Requires"] == "GPU (lance.cuda × 1), kernel ≥ 5.15.0"
    assert meta["Behavior"] == "result stability: per_call"
    assert meta["Batch size"] == "64"
    # A binding label (variable ← Secret name), not a credential.
    binding = "OPENAI_API_KEY ← fe_examples/openai_api_key (env)"
    assert meta["Secret"] == binding
    assert meta["Source digest"].startswith("sha256:")


def test_signature_rows_for_struct_scalar_and_init():
    struct = fake_function_version(
        "image_info", fields=(("width", "int32"), ("mode", "utf8"))
    )
    rows = catalog.function_signature(struct)
    assert [(r["Role"], r["Name"], r["Arrow type"]) for r in rows] == [
        ("input", "text", "utf8"),
        ("output", "width", "int32"),
        ("output", "mode", "utf8"),
    ]
    scalar = fake_function_version(
        "embed", output_type="float32", initialization=(("model", "utf8"),)
    )
    rows = catalog.function_signature(scalar)
    assert [(r["Role"], r["Name"]) for r in rows] == [
        ("input", "text"),
        ("output", "(value)"),
        ("init", "model"),
    ]


def test_signature_separates_fixed_values_from_binding_options(cfg):
    fv = function_version_from(build_openai_embedding_udf(cfg, dim=256))
    rows = catalog.function_signature(fv)
    assert {r["Name"] for r in rows if r["Role"] == "init"} == {"model", "max_retries"}
    assert [(r["Name"], r["Value"]) for r in rows if r["Role"] == "fixed"] == [
        ("dim", "256")
    ]


def test_local_functions_package_every_builder_with_its_shipped_source():
    found = catalog.local_functions(fake_config())
    # Every Function the examples register, the debugging ones included.
    assert {
        "image_info",
        "text_stats",
        "clip_image_embedding",
        "openai_embedding",
        "video_clips",
        "faulty_score",
    } <= set(found)
    info = found["image_info"]
    assert info.builder == "fe_examples.examples.images.imageinfo:build_image_info_udf"
    assert info.path == "fe_examples/examples/images/imageinfo.py"
    assert info.source.startswith("from __future__ import annotations")
    assert "def image_info(image: bytes) -> dict:" in info.source
    assert (
        info.digest
        == build_image_info_udf(fake_config()).registration_request.artifact.digest
    )


def test_shipped_source_decodes_plain_and_base64_content():
    udf = build_image_info_udf(fake_config())
    content = udf.registration_request.artifact.content
    assert catalog.shipped_source(udf) == base64.b64decode(content.data).decode()


def test_function_builders_skip_reexports():
    builders = catalog.function_builders()
    names = [f"{b.__module__}:{b.__name__}" for b in builders]
    assert len(names) == len(set(names))
    assert all(b.__module__.startswith("fe_examples.examples.") for b in builders)


def test_all_builders_ship_standalone_source_without_credentials(monkeypatch):
    cfg = fake_config(gpu=True)
    monkeypatch.setenv("OPENAI_API_KEY", "test-worker-credential")
    builders = catalog.function_builders()
    assert len(builders) == 17
    for build in builders:
        definition = build(cfg)
        source = catalog.shipped_source(definition)
        request = definition.registration_request
        assert "fe_examples" not in source
        assert "OPENAI_API_KEY" not in request.runtime.env
        for credential in (cfg.lancedb_api_key, "test-worker-credential"):
            assert credential not in source
            assert credential not in request.model_dump_json()

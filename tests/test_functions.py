"""package_udf / ensure_function behaviour."""

from __future__ import annotations

import base64
from datetime import timedelta

import pyarrow as pa
import pytest

from fe_examples.core.functions import (
    DEFAULT_WORKER_ENV,
    describe_udf,
    ensure_function,
    find_registered,
    package_udf,
)
from fe_examples.core.types import input_schema, nullable_input, vector
from fe_examples.examples import _shared
from fe_examples.examples._shared import minilm
from fe_examples.examples.fineweb import text_stats as ts
from tests._fakes import (
    FakeConn,
    FakeJob,
    entry_with_runtime,
    fake_config,
    function_version_from,
)


def test_package_udf_names_versions_and_env(cfg) -> None:
    d = ts.build_text_stats_udf(cfg)
    rr = d.registration_request
    assert rr.name == "text_stats"
    assert rr.runtime.python_version == "3.12"
    assert rr.runtime.kind == "python" and rr.runtime.gpu is None
    assert dict(rr.runtime.env) == DEFAULT_WORKER_ENV
    assert rr.signature.inputs[0].nullable is True
    assert "text_stats(text: utf8?) -> struct{" in describe_udf(d)


def test_gpu_marker_from_config_and_override() -> None:
    cfg = fake_config(gpu=True)
    assert minilm.build_minilm_udf(cfg).registration_request.runtime.kind == "python_v2"
    assert (
        minilm.build_minilm_udf(cfg, gpu=False).registration_request.runtime.kind
        == "python"
    )
    assert (
        minilm.build_minilm_udf(
            fake_config(), gpu=True
        ).registration_request.runtime.gpu
        is not None
    )


@pytest.mark.parametrize(
    ("module", "builder"),
    [
        ("debugging.faulty", "build_faulty_udf"),
        ("debugging.ffmpeg_probe", "build_ffmpeg_udf"),
        ("fineweb.text_stats", "build_text_stats_udf"),
        ("images.imageinfo", "build_image_info_udf"),
        ("pdf.document", "build_pdf_chunks_udf"),
        ("video.clips", "build_video_clips_udf"),
    ],
)
def test_cpu_functions_ignore_the_config_gpu_marker(module, builder) -> None:
    """A GPU config still gets CPU Functions for the non-model steps.

    Inheriting ``gpu: true`` would hold a GPU for scalar work, and lancedb
    0.42.0b20 warns on every build of a scalar GPU Function (#4966).
    """
    import importlib
    import warnings

    build = getattr(importlib.import_module(f"fe_examples.examples.{module}"), builder)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the scalar-GPU UserWarning fails the test
        rr = build(fake_config(gpu=True)).registration_request
    assert rr.runtime.kind == "python"
    assert rr.runtime.gpu is None


def test_globals_override_is_inlined_then_restored(cfg) -> None:
    # `dim` still travels by override: it sets the output schema, which is part
    # of the Function's identity. The checkpoint does not — it is an
    # initialization field now.
    d = minilm.build_minilm_udf(cfg, dim=8)
    src = base64.b64decode(d.registration_request.artifact.content.data).decode()
    assert "DIM = 8" in src
    assert "_MODEL = None" not in src  # the module-global cache is gone
    assert (
        d.registration_request.signature.output.arrow_type
        == "fixed_size_list<float32, 8>"
    )
    assert minilm.DIM == 384  # restored for local callers
    with pytest.raises(AttributeError, match="no module constant"):
        package_udf(ts.text_stats, cfg=cfg, name="x", globals_override={"NOPE": 1})


def test_hf_token_only_when_requested() -> None:
    cfg = fake_config(hf_token="hf_secret")  # noqa: S106
    plain = package_udf(
        ts.text_stats,
        cfg=cfg,
        name="a",
        input_schema=pa.schema([pa.field("text", pa.string())]),
        output_schema=pa.schema([pa.field("word_count", pa.int64(), nullable=False)]),
    )
    assert "HF_TOKEN" not in plain.registration_request.runtime.env
    with_token = package_udf(
        ts.text_stats,
        cfg=cfg,
        name="a",
        needs_hf_token=True,
        env={"EXTRA": "1"},
        input_schema=pa.schema([pa.field("text", pa.string())]),
        output_schema=pa.schema([pa.field("word_count", pa.int64(), nullable=False)]),
    )
    assert with_token.registration_request.runtime.env["HF_TOKEN"] == "hf_secret"  # noqa: S105
    assert with_token.registration_request.runtime.env["EXTRA"] == "1"


def _with_default(x: int, y: int = 2) -> int:
    return x + y


def test_rejects_unpackageable_shapes(cfg) -> None:
    with pytest.raises(TypeError, match="default"):
        package_udf(_with_default, cfg=cfg, name="d")
    with pytest.raises(TypeError, match="plain function"):
        package_udf(str.upper, cfg=cfg, name="m")  # type: ignore[arg-type]

    def make():
        k = 3

        def inner(x: int) -> int:
            return x + k

        return inner

    with pytest.raises(TypeError, match="closure"):
        package_udf(make(), cfg=cfg, name="c")


def test_ensure_function_registers_again_and_gets_the_same_version(cfg) -> None:
    """0.41+ catalogs report no runtime, so nothing is reused client-side.

    The server is content-addressed: identical content returns the same version.
    """
    conn = FakeConn()
    d = ts.build_text_stats_udf(cfg)
    fv = ensure_function(conn, d, timeout=timedelta(minutes=1))
    assert fv.name == "text_stats" and len(conn.registered) == 1
    again = ensure_function(conn, d, timeout=timedelta(minutes=1))
    assert again == fv and len(conn.registered) == 2


def test_ensure_function_reuses_a_version_with_a_comparable_runtime(cfg) -> None:
    conn = FakeConn()
    d = ts.build_text_stats_udf(cfg)
    entry = entry_with_runtime(d, version="7")
    conn.list_functions = lambda **_: [entry]
    assert ensure_function(conn, d, timeout=timedelta(minutes=1)) is entry
    assert conn.registered == []
    ensure_function(conn, d, timeout=timedelta(minutes=1), reuse=False)
    assert len(conn.registered) == 1


def test_find_registered_ignores_other_digests(cfg) -> None:
    a = ts.build_text_stats_udf(cfg)
    other = entry_with_runtime(minilm.build_minilm_udf(cfg))
    other.name = a.registration_request.name
    conn = FakeConn()
    conn.list_functions = lambda **_: [other]
    assert find_registered(conn, a) is None
    conn.list_functions = lambda **_: [other, entry_with_runtime(a)]
    assert find_registered(conn, a) is not None


def test_ensure_function_propagates_registration_failure(cfg) -> None:
    from lancedb.exceptions import JobFailedError

    conn = FakeConn(register_job=FakeJob("job-register", state="failed"))
    with pytest.raises(JobFailedError):
        ensure_function(
            conn, ts.build_text_stats_udf(cfg), timeout=timedelta(seconds=1)
        )


def test_shared_package_is_import_cheap() -> None:
    import sys

    assert _shared is not None
    assert "torch" not in sys.modules and "sentence_transformers" not in sys.modules


# --- class Functions (lancedb 0.41) ------------------------------------------


def test_package_udf_accepts_a_module_level_class(cfg) -> None:
    from fe_examples.examples._shared.clip import clip_image_embedding

    d = package_udf(
        clip_image_embedding,
        cfg=cfg,
        name="cls",
        input_schema=input_schema(nullable_input("image", pa.binary())),
        output_schema=vector("embedding", 512),
    )
    rr = d.registration_request
    assert [f.name for f in rr.signature.initialization] == ["model_name", "pretrained"]
    src = base64.b64decode(rr.artifact.content.data).decode()
    assert "class clip_image_embedding:" in src


def test_rejects_unpackageable_class_shapes(cfg) -> None:
    import fe_examples.core.functions as fns

    class NoCall:
        def __init__(self, a: int):
            self.a = a

    NoCall.__module__ = "fe_examples.fake"
    NoCall.__qualname__ = "NoCall"
    with pytest.raises(TypeError, match="no __call__"):
        fns._check_packageable(NoCall)

    class CallHasDefault:
        def __call__(self, x: int = 1) -> int:
            return x

    CallHasDefault.__module__ = "fe_examples.fake"
    CallHasDefault.__qualname__ = "CallHasDefault"
    with pytest.raises(TypeError, match="default"):
        fns._check_packageable(CallHasDefault)

    class InitUnannotated:
        def __init__(self, a):
            self.a = a

        def __call__(self, x: int) -> int:
            return x

    InitUnannotated.__module__ = "fe_examples.fake"
    InitUnannotated.__qualname__ = "InitUnannotated"
    with pytest.raises(TypeError, match="lack annotations"):
        fns._check_packageable(InitUnannotated)


def test_rejects_a_nested_class(cfg) -> None:
    import fe_examples.core.functions as fns

    class Nested:  # qualname carries the enclosing function
        def __call__(self, x: int) -> int:
            return x

    Nested.__module__ = "fe_examples.fake"
    with pytest.raises(TypeError, match="module level"):
        fns._check_packageable(Nested)


def test_find_registered_survives_a_listing_that_fails_on_iteration(cfg) -> None:
    """0.41's ``Listing`` is lazy: the request happens while iterating.

    A missing namespace therefore raises from the ``for`` loop, not from the
    ``list_functions`` call, so guarding only the call lets it escape and kill
    the step. Reuse is an optimization; it must degrade to "register again".
    """

    def exploding_listing():
        raise RuntimeError("404 Namespace not found: fe_examples")
        yield  # pragma: no cover - never reached, makes this a generator

    class LazyFailingConn:
        def list_functions(self, **_kwargs):
            return exploding_listing()

    assert find_registered(LazyFailingConn(), ts.build_text_stats_udf(cfg)) is None


def test_find_registered_never_reuses_an_unverifiable_environment(
    cfg, monkeypatch
) -> None:
    """A pin bump keeps the source digest; reusing on it would run the old env.

    A version registered before the server exposed runtime identity reports
    ``source_digest`` but no ``runtime_digest``, so a matching digest alone is
    not enough.
    """
    from fe_examples.examples.openai_api.probe import build_openai_probe_udf

    old = build_openai_probe_udf(cfg)
    monkeypatch.setenv("OPENAI_PACKAGE_SPEC", "openai==9.9.9")
    new = build_openai_probe_udf(cfg)
    assert (
        old.registration_request.artifact.digest
        == new.registration_request.artifact.digest
    )
    assert old.registration_request.runtime != new.registration_request.runtime

    conn = FakeConn()
    fv = function_version_from(old)  # a real 0.42 FunctionVersion: no runtime
    assert fv.source_digest == old.registration_request.artifact.digest
    conn.list_functions = lambda **_: [fv]
    assert find_registered(conn, old) is None
    conn.list_functions = lambda **_: [entry_with_runtime(old)]
    assert find_registered(conn, old) is not None
    assert find_registered(conn, new) is None  # same source, other packages


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("runtime_digest", None),  # reports `runtime` but no comparable digest
        ("signature", None),
        ("batch_size", 64),
        ("max_concurrency", 2),
        ("row_timeout_seconds", 30.0),
    ],
)
def test_find_registered_needs_every_registration_input_to_match(
    cfg, field, value
) -> None:
    """lancedb 0.42.0b20's reuse rule: source, runtime digest, signature,
    execution controls and Secrets all match, or the version is not reused."""
    d = ts.build_text_stats_udf(cfg)
    entry = entry_with_runtime(d)
    conn = FakeConn()
    conn.list_functions = lambda **_: [entry]
    assert find_registered(conn, d) is entry
    setattr(entry, field, value)
    assert find_registered(conn, d) is None

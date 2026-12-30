"""Native Function definitions and catalog reuse."""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pyarrow as pa
import pytest
from lancedb import FunctionDefinition, col, function

from fe_examples.core.functions import (
    DEFAULT_WORKER_ENV,
    describe_udf,
    ensure_function,
    find_registered,
)
from fe_examples.examples import _shared
from fe_examples.examples._shared import clip, minilm
from fe_examples.examples.fineweb import text_stats as ts
from fe_examples.examples.openai_api.bulk_embedding import (
    build_openai_bulk_embedding_udf,
)
from tests._fakes import (
    FakeConn,
    FakeJob,
    entry_with_runtime,
    fake_config,
    function_version_from,
)


def test_text_stats_name_runtime_and_env() -> None:
    d = ts.text_stats
    rr = d.registration_request
    assert rr.name == "text_stats"
    # lancedb's default, the client's version; requires-python pins it to 3.12.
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
    ("module", "symbol"),
    [
        ("debugging.faulty", "faulty_score"),
        ("debugging.ffmpeg_probe", "ffmpeg_version"),
        ("fineweb.text_stats", "text_stats"),
        ("images.imageinfo", "image_info"),
        ("openai_api.decisions", "openai_product_signals"),
        ("openai_api.decisions", "openai_fineweb_signals"),
        ("openai_api.moderation", "openai_moderation"),
        ("openai_api.probe", "openai_probe"),
        ("pdf.document", "pdf_chunks"),
        ("video.clips", "build_video_clips_udf"),
    ],
)
def test_cpu_functions_ignore_the_config_gpu_marker(module, symbol) -> None:
    """A GPU config still gets CPU Functions for the non-model steps.

    Inheriting ``gpu: true`` would hold a GPU for scalar work, and lancedb
    0.42.0b20 warns on every build of a scalar GPU Function (#4966).
    """
    import importlib
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the scalar-GPU UserWarning fails the test
        source = getattr(
            importlib.import_module(f"fe_examples.examples.{module}"), symbol
        )
        definition = (
            source
            if isinstance(source, FunctionDefinition)
            else source(fake_config(gpu=True))
        )
        rr = definition.registration_request
    assert rr.runtime.kind == "python"
    assert rr.runtime.gpu is None


def test_minilm_versions_keep_independent_widths(cfg) -> None:
    class Model:
        def __init__(self, width):
            self.width = width

        def encode(self, payload, **_kwargs):
            return np.ones((len(payload), self.width), dtype="float32")

    definitions = [minilm.build_minilm_udf(cfg, dim=n) for n in (384, 512)]
    assert len({d.registration_request.artifact.digest for d in definitions}) == 1
    for d, width in zip(definitions, (384, 512), strict=True):
        sig = d.registration_request.signature
        assert sig.output.arrow_type == f"fixed_size_list<float32, {width}>"
        assert [(i.field.name, i.value) for i in sig.fixed_initialization] == [
            ("dim", width)
        ]
        instance = d(model_id="stub", max_seq_length=128)
        assert instance.model_id == "stub" and instance.max_seq_length == 128

        instance._model = Model(width)
        result = instance(pa.array(["text", None, " "]))
        assert result.type.list_size == width
        assert result.to_pylist() == [[1.0] * width, [0.0] * width, [0.0] * width]


def test_minilm_fixed_width_cannot_be_overridden(cfg) -> None:
    d = minilm.build_minilm_udf(cfg)
    with pytest.raises(TypeError, match="dim"):
        d(dim=512)
    with pytest.raises(ValueError, match=r"cannot override.*dim"):
        d.dry_run(pa.record_batch({"text": ["example"]}), init={"dim": 512})
    version = function_version_from(d)
    with pytest.raises(TypeError, match="dim"):
        version(text=col("text"), dim=384)


def test_concurrent_packaging_keeps_widths_separate(cfg) -> None:
    def package(width):
        d = minilm.build_minilm_udf(cfg, dim=width)
        return d().dim, d.registration_request.artifact.digest

    widths = [384, 512, 768, 1024] * 4
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(package, widths))
    assert [width for width, _ in results] == widths
    assert len({digest for _, digest in results}) == 1
    assert minilm.DIM == 384


def test_bulk_cache_overrides_worker_default(cfg, monkeypatch) -> None:
    monkeypatch.setitem(DEFAULT_WORKER_ENV, "TIKTOKEN_CACHE_DIR", "default")
    env = build_openai_bulk_embedding_udf(cfg).registration_request.runtime.env
    assert env["TIKTOKEN_CACHE_DIR"] == "/run/lance/work/tiktoken_cache"
    assert env["HF_HOME"] == DEFAULT_WORKER_ENV["HF_HOME"]
    assert DEFAULT_WORKER_ENV["TIKTOKEN_CACHE_DIR"] == "default"


def _with_default(x: int, y: int = 2) -> int:
    return x + y


def _make_closure():
    k = 3

    def inner(x: int) -> int:
        return x + k

    return inner


def _make_nested_class():
    class Nested:
        def __call__(self, x: int) -> int:
            return x

    return Nested


class _NoCall:
    def __init__(self, a: int):
        self.a = a


class _CallHasDefault:
    def __call__(self, x: int = 1) -> int:
        return x


class _InitUnannotated:
    def __init__(self, a):
        self.a = a

    def __call__(self, x: int) -> int:
        return x


_NOT_A_FUNCTION = "synchronous Python function or a class"


@pytest.mark.parametrize(
    ("target", "match"),
    [
        pytest.param(_with_default, "defaults are not supported", id="call-default"),
        pytest.param(_make_closure(), "closure", id="closure"),
        pytest.param(
            functools.partial(_with_default, y=1), _NOT_A_FUNCTION, id="partial"
        ),
        pytest.param(str.upper, _NOT_A_FUNCTION, id="builtin-method"),
        pytest.param(lambda x: x, "lambda", id="lambda"),
        pytest.param(_make_nested_class(), "module level", id="nested-class"),
        pytest.param(_NoCall, "__call__", id="class-without-call"),
        pytest.param(
            _CallHasDefault, "defaults are not supported", id="class-call-default"
        ),
        pytest.param(
            _InitUnannotated, "initialization annotations", id="init-unannotated"
        ),
    ],
)
def test_lancedb_rejects_the_shapes_authoring_rule_1_forbids(target, match) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        function(name="x")(target)


def test_ensure_function_registers_again_and_gets_the_same_version() -> None:
    """A catalog without runtime digests requires a second registration.

    The server is content-addressed: identical content returns the same version.
    """
    conn = FakeConn()
    d = ts.text_stats
    fv = ensure_function(conn, d, timeout=timedelta(minutes=1))
    assert fv.name == "text_stats" and len(conn.registered) == 1
    again = ensure_function(conn, d, timeout=timedelta(minutes=1))
    assert again == fv and len(conn.registered) == 2


def test_ensure_function_reuses_a_version_with_a_comparable_runtime() -> None:
    conn = FakeConn()
    d = ts.text_stats
    entry = entry_with_runtime(d, version="7")
    conn.list_functions = lambda **_: [entry]
    assert ensure_function(conn, d, timeout=timedelta(minutes=1)) is entry
    assert conn.registered == []
    ensure_function(conn, d, timeout=timedelta(minutes=1), reuse=False)
    assert len(conn.registered) == 1


def test_find_registered_ignores_other_digests(cfg) -> None:
    a = ts.text_stats
    other = entry_with_runtime(minilm.build_minilm_udf(cfg))
    other.name = a.registration_request.name
    conn = FakeConn()
    conn.list_functions = lambda **_: [other]
    assert find_registered(conn, a) is None
    conn.list_functions = lambda **_: [other, entry_with_runtime(a)]
    assert find_registered(conn, a) is not None


def test_ensure_function_propagates_registration_failure() -> None:
    from lancedb.exceptions import JobFailedError

    conn = FakeConn(register_job=FakeJob("job-register", state="failed"))
    with pytest.raises(JobFailedError):
        ensure_function(conn, ts.text_stats, timeout=timedelta(seconds=1))


def test_shared_package_is_import_cheap() -> None:
    import sys

    assert _shared is not None
    assert "torch" not in sys.modules and "sentence_transformers" not in sys.modules


def test_catalog_distinguishes_fixed_arguments_with_identical_schema(cfg) -> None:
    first = clip.build_clip_udf(cfg)
    other = clip.build_clip_udf(cfg, pretrained="openai")
    a, b = first.registration_request, other.registration_request
    assert a.artifact.digest == b.artifact.digest
    assert a.runtime.digest == b.runtime.digest
    assert a.signature.output == b.signature.output
    assert a.signature.initialization == b.signature.initialization == ()
    assert a.signature.fixed_initialization != b.signature.fixed_initialization

    conn = FakeConn()
    entry = entry_with_runtime(first)
    conn.list_functions = lambda **_: [entry]
    assert find_registered(conn, clip.build_clip_udf(cfg)) is entry
    assert find_registered(conn, other) is None

    # Even without a comparable runtime digest, the server must distinguish
    # the two versions and return the same version for a repeated request.
    conn = FakeConn()
    one, two, again = [
        ensure_function(conn, definition, timeout=cfg.register_timeout)
        for definition in (first, other, clip.build_clip_udf(cfg, pretrained="openai"))
    ]
    assert one.version != two.version == again.version


def test_find_registered_survives_a_listing_that_fails_on_iteration() -> None:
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

    assert find_registered(LazyFailingConn(), ts.text_stats) is None


def test_decorated_function_reads_package_override_at_import(monkeypatch) -> None:
    import subprocess
    import sys

    monkeypatch.setenv("OPENAI_PACKAGE_SPEC", "openai==9.9.9")
    code = """
from fe_examples.examples.openai_api.probe import openai_probe
print(*openai_probe.registration_request.runtime.environment.packages)
"""
    result = subprocess.run(  # noqa: S603 - our own interpreter and code
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "openai==9.9.9"


def test_find_registered_never_reuses_an_unverifiable_environment(
    cfg, monkeypatch
) -> None:
    """A pin bump keeps the source digest; reusing on it would run the old env.

    A version registered before the server exposed runtime identity reports
    ``source_digest`` but no ``runtime_digest``, so a matching digest alone is
    not enough.
    """
    from fe_examples.examples.openai_api.embedding import build_openai_embedding_udf

    old = build_openai_embedding_udf(cfg)
    monkeypatch.setenv("OPENAI_PACKAGE_SPEC", "openai==9.9.9")
    new = build_openai_embedding_udf(cfg)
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
def test_find_registered_needs_every_registration_input_to_match(field, value) -> None:
    """lancedb 0.42.0b20's reuse rule: source, runtime digest, signature,
    execution controls and Secrets all match, or the version is not reused."""
    d = ts.text_stats
    entry = entry_with_runtime(d)
    conn = FakeConn()
    conn.list_functions = lambda **_: [entry]
    assert find_registered(conn, d) is entry
    setattr(entry, field, value)
    assert find_registered(conn, d) is None

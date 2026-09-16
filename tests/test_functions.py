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
from fe_examples.examples import _shared
from fe_examples.examples._shared import minilm
from fe_examples.examples.fineweb import text_stats as ts
from tests._fakes import FakeConn, FakeJob, fake_config, function_version_from


def test_package_udf_names_versions_and_env(cfg) -> None:
    d = ts.build_text_stats_udf(cfg)
    rr = d.registration_request
    assert rr.name == "fe_examples.text_stats"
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


def test_globals_override_is_inlined_then_restored(cfg) -> None:
    d = minilm.build_minilm_udf(cfg, model_id="org/model", dim=8)
    src = base64.b64decode(d.registration_request.artifact.content.data).decode()
    assert (
        "MODEL_ID = 'org/model'" in src and "DIM = 8" in src and "_MODEL = None" in src
    )
    assert (
        d.registration_request.signature.output.arrow_type
        == "fixed_size_list<float32, 8>"
    )
    assert (
        minilm.MODEL_ID == "sentence-transformers/all-MiniLM-L6-v2"
        and minilm.DIM == 384
    )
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


def test_ensure_function_registers_then_reuses(cfg) -> None:
    conn = FakeConn()
    d = ts.build_text_stats_udf(cfg)
    fv = ensure_function(conn, d, timeout=timedelta(minutes=1))
    assert fv.name == "fe_examples.text_stats" and len(conn.registered) == 1
    again = ensure_function(conn, d, timeout=timedelta(minutes=1))
    assert again == fv and len(conn.registered) == 1  # reused via list_functions
    forced = ensure_function(conn, d, timeout=timedelta(minutes=1), reuse=False)
    assert forced == fv and len(conn.registered) == 2


def test_find_registered_ignores_other_digests(cfg) -> None:
    conn = FakeConn()
    a = ts.build_text_stats_udf(cfg)
    other = function_version_from(minilm.build_minilm_udf(cfg))
    conn.functions.append(other)
    assert find_registered(conn, a) is None
    conn.functions.append(function_version_from(a))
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

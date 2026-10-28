"""Tests for the debugging Functions: the faulty scorer and the conda ffmpeg probe."""

from __future__ import annotations

import base64

import pytest

from fe_examples.core.config import Config
from fe_examples.examples.debugging import EXAMPLE, faulty, seed_errors
from fe_examples.examples.debugging.faulty import build_faulty_udf, faulty_score
from fe_examples.examples.debugging.ffmpeg_probe import (
    build_ffmpeg_udf,
    ffmpeg_version,
)


def _source(udf_def) -> str:
    return base64.b64decode(udf_def.registration_request.artifact.content.data).decode()


# --- faulty_score ---------------------------------------------------------------


def test_faulty_score_raises_on_multiples_of_fail_every():
    with pytest.raises(ValueError, match="synthetic failure for value 14"):
        faulty_score(14)
    with pytest.raises(ValueError):
        faulty_score(7)


def test_faulty_score_scores_other_values():
    assert faulty_score(3) == 0.3
    assert faulty_score(1) == 0.1
    assert isinstance(faulty_score(20), float)


def test_faulty_udf_declares_a_nullable_input(cfg: Config):
    # Explicit schemas, not hints: a bare `value: int` hint is a *non-nullable*
    # parameter, and the server refuses to bind one to a cluster column (every
    # column is nullable) with "type or nullability does not match".
    rr = build_faulty_udf(cfg).registration_request
    assert rr.name == "faulty_score"
    assert [(p.name, p.arrow_type, p.nullable) for p in rr.signature.inputs] == [
        ("value", "int64", True)
    ]
    assert rr.signature.output.arrow_type == "float64"
    assert rr.runtime.python_version == "3.12"
    assert rr.runtime.environment.kind == "pip"
    assert rr.runtime.environment.packages == ()


def test_faulty_udf_default_inlines_module_constant(cfg: Config):
    assert "FAIL_EVERY = 7" in _source(build_faulty_udf(cfg))


def test_faulty_udf_override_inlines_zero_and_restores_module(cfg: Config):
    udf_def = build_faulty_udf(cfg, fail_every=0)
    assert "FAIL_EVERY = 0" in _source(udf_def)
    assert faulty.FAIL_EVERY == 7
    # A different override changes the content digest (versions are content-addressed).
    other = build_faulty_udf(cfg, fail_every=5)
    assert "FAIL_EVERY = 5" in _source(other)
    assert (
        other.registration_request.artifact.digest
        != udf_def.registration_request.artifact.digest
    )
    assert faulty.FAIL_EVERY == 7


def test_faulty_artifact_execs_in_fresh_namespace(cfg: Config):
    ns: dict = {}
    exec(_source(build_faulty_udf(cfg)), ns)
    fn = ns["faulty_score"]
    assert fn(3) == 0.3
    with pytest.raises(ValueError):
        fn(14)

    disabled: dict = {}
    exec(_source(build_faulty_udf(cfg, fail_every=0)), disabled)
    assert disabled["faulty_score"](14) == 1.4


# --- ffmpeg_version -------------------------------------------------------------


def test_ffmpeg_version_returns_a_string_whether_or_not_ffmpeg_is_installed():
    value = ffmpeg_version(1)
    assert isinstance(value, str) and value
    assert "\n" not in value


def test_ffmpeg_udf_uses_conda_backend(cfg: Config):
    rr = build_ffmpeg_udf(cfg).registration_request
    assert rr.name == "ffmpeg_version"
    env = rr.runtime.environment
    assert env.kind == "conda"
    assert "ffmpeg" in env.packages
    assert env.channels == ("conda-forge",)
    assert [(p.name, p.arrow_type) for p in rr.signature.inputs] == [("id", "int64")]
    assert rr.signature.output.arrow_type == "utf8"
    assert rr.runtime.python_version == "3.12"


def test_ffmpeg_artifact_execs_in_fresh_namespace(cfg: Config):
    src = _source(build_ffmpeg_udf(cfg))
    assert "import subprocess" in src
    ns: dict = {}
    exec(src, ns)
    assert isinstance(ns["ffmpeg_version"](1), str)


def test_ffmpeg_version_reports_missing_binary(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PATH", "")
    value = ffmpeg_version(1)
    assert value.startswith("ffmpeg unavailable:")
    assert "FileNotFoundError" in value


# --- seed_errors helpers + spec -------------------------------------------------


def test_seed_batch_and_expected_failures():
    batch = seed_errors.seed_batch(10)
    assert batch.column("id").to_pylist() == list(range(1, 11))
    assert batch.column("value").to_pylist() == list(range(1, 11))
    assert seed_errors.expected_failures(40, 7) == [7, 14, 21, 28, 35]
    assert seed_errors.expected_failures(40, 0) == []


def test_example_spec():
    assert EXAMPLE.name == "debugging"
    assert EXAMPLE.modality == "debugging"
    assert [s.key for s in EXAMPLE.steps] == ["demo-errors", "demo-ffmpeg"]
    errors = EXAMPLE.step("demo-errors")
    params = {p.name: p for p in errors.params}
    assert params["fail_every"].default == 7 and params["fail_every"].min == 0
    assert params["rows"].default == 40
    assert "failed job" in errors.description.lower()
    assert all(not s.gpu for s in EXAMPLE.steps)

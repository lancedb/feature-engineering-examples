"""The OpenAI probe Function and the openai-setup step, offline.

``openai.OpenAI`` is replaced by a stub whose ``models.list()`` returns models
or raises the SDK's real exception classes, so no test reaches the network.
"""

from __future__ import annotations

import base64
import logging
import re
from typing import ClassVar

import httpx2
import openai
import pytest

from fe_examples.core.package_specs import package_spec
from fe_examples.core.secrets import OPENAI_SECRET, MissingSecretError
from fe_examples.core.types import output_fields
from fe_examples.examples.openai_api import setup
from fe_examples.examples.openai_api.probe import (
    PROBE_FIELDS,
    build_openai_probe_udf,
    openai_probe,
)
from tests._fakes import FakeConn, fake_config

MODELS_URL = "https://api.openai.com/v1/models"
# What OpenAI's 401 message looks like: it echoes a masked fragment of the key.
LEAKY_MESSAGE = "Incorrect API key provided: sk-abc*****wxyz."


class _Model:
    def __init__(self, model_id: str):
        self.id = model_id


def _client(*, models=(), error: Exception | None = None):
    """An ``openai.OpenAI`` stand-in that records the key it was given."""

    class Client:
        seen_keys: ClassVar[list[str]] = []

        def __init__(self, *, api_key, max_retries, timeout):
            Client.seen_keys.append(api_key)
            self.models = self

        def list(self):
            if error is not None:
                raise error
            return [_Model(m) for m in models]

    return Client


def _status_error(status: int, code: str) -> openai.APIStatusError:
    request = httpx2.Request("GET", MODELS_URL)
    response = httpx2.Response(status, request=request)
    return openai.APIStatusError(
        LEAKY_MESSAGE, response=response, body={"code": code, "message": LEAKY_MESSAGE}
    )


def test_probe_ok_when_the_key_arrives_and_every_model_is_listed(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    client = _client(models=("a", "b", "c"))
    monkeypatch.setattr(openai, "OpenAI", client)
    assert openai_probe("a, b") == {
        "reachable": True,
        "status": "ok: key delivered; 3 models listed",
    }
    assert client.seen_keys == ["sk-real"]


def test_probe_names_models_the_key_cannot_list(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    monkeypatch.setattr(openai, "OpenAI", _client(models=("a",)))
    out = openai_probe("a,gpt-6-luna")
    assert out["reachable"] is True
    assert out["status"] == "key delivered; 1 models listed; not listed: gpt-6-luna"


def test_probe_tests_egress_even_without_a_key(monkeypatch) -> None:
    """A 401 is an HTTP answer: the worker reached OpenAI, the Secret did not arrive."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = _client(error=_status_error(401, "invalid_api_key"))
    monkeypatch.setattr(openai, "OpenAI", client)
    out = openai_probe(None)
    assert out["reachable"] is True
    assert out["status"] == (
        "no OPENAI_API_KEY (Secret not delivered); HTTP 401 (invalid_api_key)"
    )
    assert client.seen_keys == ["not-delivered"]


def test_probe_status_never_carries_the_api_message(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-abc-wxyz")
    monkeypatch.setattr(
        openai, "OpenAI", _client(error=_status_error(401, "invalid_api_key"))
    )
    out = openai_probe("a")
    assert "sk-" not in out["status"] and "Incorrect" not in out["status"]


def test_probe_reports_unreachable_with_the_transport_cause(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    error = openai.APIConnectionError(request=httpx2.Request("GET", MODELS_URL))
    error.__cause__ = OSError("[Errno 101] Network is unreachable")
    monkeypatch.setattr(openai, "OpenAI", _client(error=error))
    out = openai_probe("a")
    assert out == {
        "reachable": False,
        "status": "key delivered; api.openai.com unreachable "
        "(OSError: [Errno 101] Network is unreachable)",
    }


def test_probe_never_raises(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    monkeypatch.setattr(openai, "OpenAI", _client(error=KeyError("surprise")))
    assert openai_probe("a") == {
        "reachable": False,
        "status": "key delivered; KeyError",
    }


def test_probe_packaging(monkeypatch) -> None:
    cfg = fake_config(gpu=True)  # a GPU config still gets a CPU probe
    d = build_openai_probe_udf(cfg)
    rr = d.registration_request
    assert rr.name == "openai_probe"
    assert rr.runtime.gpu is None
    assert list(rr.runtime.environment.packages) == [package_spec("openai")]
    assert [p.nullable for p in rr.signature.inputs] == [True]
    assert output_fields(d) == list(PROBE_FIELDS)
    assert "OPENAI_API_KEY" not in rr.runtime.env  # it arrives as a Secret
    # The shipped source runs as a worker would, against the stub client.
    src = base64.b64decode(rr.artifact.content.data).decode()
    assert "TIMEOUT_S = 20.0" in src
    ns: dict = {}
    exec(compile(src, "<udf>", "exec"), ns)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    monkeypatch.setattr(openai, "OpenAI", _client(models=("a",)))
    assert ns["openai_probe"]("a")["status"].startswith("ok")


# --- openai-setup -------------------------------------------------------------


def test_store_key_creates_rotates_and_reuses(monkeypatch, cfg, caplog) -> None:
    caplog.set_level(logging.INFO, logger="fe_examples")
    conn = FakeConn()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-first")
    binding = setup.store_key(conn, cfg)
    assert binding.secret_name == OPENAI_SECRET
    monkeypatch.setenv("OPENAI_API_KEY", "sk-second")
    setup.store_key(conn, cfg)
    assert conn.secrets[(("fe_examples",), OPENAI_SECRET)] == "sk-second"
    monkeypatch.delenv("OPENAI_API_KEY")
    setup.store_key(conn, cfg)  # stored one is used
    assert "created Secret fe_examples/openai_api_key" in caplog.text
    assert "rotated Secret fe_examples/openai_api_key" in caplog.text
    assert "using the stored Secret" in caplog.text
    assert "sk-first" not in caplog.text and "sk-second" not in caplog.text


def test_store_key_without_a_key_or_a_secret_says_what_to_run(monkeypatch, cfg) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(
        MissingSecretError, match=re.escape("OPENAI_API_KEY=sk-... uv run")
    ):
        setup.store_key(FakeConn(), cfg)


def test_setup_run_binds_the_probe_with_the_secret(monkeypatch, cfg) -> None:
    conn = FakeConn()
    monkeypatch.setattr(setup, "connect", lambda _cfg: conn)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    # The fake fills placeholders, which the probe rightly reads as a failure.
    with pytest.raises(setup.ProbeFailedError, match="did not pass"):
        setup.run(cfg, models="m1")
    table = conn.tables["fe_examples_openai_probe"]
    assert table.rows[0]["models"] == "m1"
    assert {"reachable", "status"} <= set(table.schema.names)
    (fv,) = conn.functions
    assert fv.name == "openai_probe" and fv.secret_bindings
    monkeypatch.setattr(setup, "report", lambda _row: True)
    setup.run(cfg, models="m2")  # re-created, so the row is computed again
    assert conn.tables["fe_examples_openai_probe"].rows[0]["models"] == "m2"


@pytest.mark.parametrize(
    ("row", "passed", "hint"),
    [
        ({"reachable": True, "status": "ok: key delivered; 3 models listed"}, True, ""),
        (
            {"reachable": False, "status": "key delivered; unreachable"},
            False,
            "outbound",
        ),
        (
            {"reachable": True, "status": "no OPENAI_API_KEY (Secret not delivered)"},
            False,
            "did not reach the worker",
        ),
        ({"reachable": True, "status": "key delivered; HTTP 401 (x)"}, False, "rotate"),
        (
            {
                "reachable": True,
                "status": "key delivered; 9 models listed; not listed: gpt-6-luna",
            },
            True,
            "steps that need it: openai-classify, openai-rate",
        ),
        ({}, False, ""),
    ],
)
def test_report_explains_each_outcome(row, passed, hint, caplog) -> None:
    caplog.set_level(logging.INFO, logger="fe_examples")
    assert setup.report(row) is passed
    assert hint in caplog.text

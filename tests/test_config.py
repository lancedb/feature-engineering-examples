"""Config loading: file, env fallbacks, overrides, prefixing, validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from fe_examples.core.config import (
    ENV_API_KEY,
    ENV_HOST_OVERRIDE,
    Config,
    load_config,
    normalize_db_uri,
)


def test_load_config_reads_file_and_defaults(config_yaml: Path) -> None:
    cfg = load_config(config_yaml)
    assert cfg.lancedb_api_key == "key"
    assert cfg.host_override == "http://h"
    assert cfg.db_uri == "db://demos"
    assert cfg.table_prefix == "fe_examples_"
    assert cfg.gpu is False
    assert cfg.on_binding_conflict == "clone"


def test_load_config_warns_about_retired_keys(
    config_yaml: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config_yaml.write_text(
        config_yaml.read_text() + "python_version: '3.11'\nhf_token: hf_x\n"
    )
    with caplog.at_level("WARNING", logger="fe_examples.core.config"):
        cfg = load_config(config_yaml)
    assert not hasattr(cfg, "python_version") and not hasattr(cfg, "hf_token")
    ignored = [r.getMessage() for r in caplog.records if "is ignored" in r.getMessage()]
    assert len(ignored) == 2
    assert "'python_version'" in ignored[0] and "'hf_token'" in ignored[1]
    assert "hf_x" not in caplog.text  # the value itself is never logged


def test_overrides_win_over_file(config_yaml: Path) -> None:
    cfg = load_config(config_yaml, db_uri_override="other", gpu_override=True)
    assert cfg.db_uri == "db://other"  # scheme restored
    assert cfg.gpu is True


def test_missing_file_requires_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.delenv(ENV_HOST_OVERRIDE, raising=False)
    with pytest.raises(RuntimeError, match="lancedb_api_key, host_override"):
        load_config(tmp_path / "nope.yaml")
    monkeypatch.setenv(ENV_API_KEY, "envkey")
    monkeypatch.setenv(ENV_HOST_OVERRIDE, "http://env")
    cfg = load_config(tmp_path / "nope.yaml")
    assert (cfg.lancedb_api_key, cfg.host_override) == ("envkey", "http://env")


def test_partial_file_names_the_missing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_HOST_OVERRIDE, raising=False)
    path = tmp_path / "config.yaml"
    path.write_text("lancedb_api_key: k\n")
    with pytest.raises(RuntimeError, match="host_override"):
        load_config(path)


def test_gpu_string_values_are_coerced(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text('lancedb_api_key: k\nhost_override: http://h\ngpu: "true"\n')
    assert load_config(path).gpu is True
    path.write_text('lancedb_api_key: k\nhost_override: http://h\ngpu: "false"\n')
    assert load_config(path).gpu is False


def test_invalid_conflict_policy_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "lancedb_api_key: k\nhost_override: http://h\non_binding_conflict: maybe\n"
    )
    with pytest.raises(RuntimeError, match="on_binding_conflict"):
        load_config(path)


def test_empty_prefix_is_honoured(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text('lancedb_api_key: k\nhost_override: http://h\ntable_prefix: ""\n')
    cfg = load_config(path)
    assert cfg.table_prefix == ""
    assert cfg.table("images") == "images"
    assert cfg.function("f") == "f"


def test_table_and_function_naming() -> None:
    cfg = Config(lancedb_api_key="k", host_override="h", table_prefix="fe_examples_")
    assert cfg.table("images") == "fe_examples_images"
    assert cfg.function("image_info") == "image_info"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("db://demos", "db://demos"),
        ("demos", "db://demos"),
        ("s3://bucket/path", "s3://bucket/path"),
        ("./local", "./local"),
        ("", ""),
    ],
)
def test_normalize_db_uri(given: str, expected: str) -> None:
    assert normalize_db_uri(given) == expected


# --- database name + auto-create ---------------------------------------------


@pytest.mark.parametrize(
    "db_uri, expected",
    [
        ("db://demos", "demos"),
        ("db://my-db", "my-db"),
        ("db://demos/", "demos"),
    ],
)
def test_database_name_strips_the_scheme(db_uri: str, expected: str) -> None:
    from tests._fakes import fake_config

    assert replace(fake_config(), db_uri=db_uri).database_name == expected


def test_create_database_if_missing_defaults_on_and_can_be_turned_off(
    tmp_path: Path,
) -> None:
    base = {
        "lancedb_api_key": "k",
        "host_override": "http://host",
        "db_uri": "db://demos",
    }
    path = tmp_path / "config.yaml"

    path.write_text(yaml.safe_dump(base))
    assert load_config(path).create_database_if_missing is True

    path.write_text(yaml.safe_dump({**base, "create_database_if_missing": False}))
    assert load_config(path).create_database_if_missing is False

    # A quoted "false" is truthy in YAML; the loader normalizes it.
    path.write_text(yaml.safe_dump({**base, "create_database_if_missing": "false"}))
    assert load_config(path).create_database_if_missing is False

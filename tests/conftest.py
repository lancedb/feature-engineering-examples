"""Shared fixtures: synthetic media and a test Config."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest

from fe_examples.core.config import Config
from fe_examples.core.utils.pdfs import make_sample_pdf
from tests._fakes import fake_config


def make_png(
    color: tuple[int, int, int] = (200, 30, 30), size: tuple[int, int] = (64, 48)
) -> bytes:
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def make_pdf(text: str = "Hello chunker world") -> bytes:
    return make_sample_pdf([text])


@pytest.fixture
def cfg() -> Config:
    return fake_config()


@pytest.fixture
def make_png_bytes():
    def _make(
        width: int = 64, height: int = 48, color: tuple[int, int, int] = (200, 30, 30)
    ) -> bytes:
        return make_png(color, (width, height))

    return _make


@pytest.fixture
def png_bytes() -> bytes:
    return make_png()


@pytest.fixture
def pdf_bytes() -> bytes:
    return make_sample_pdf(
        [
            "LanceDB stores multimodal data in the Lance format. " * 20,
            "Feature Engineering V2 registers Python Functions as source text. " * 20,
        ]
    )


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    (pdfs / "a.pdf").write_bytes(make_pdf("Document A"))
    (pdfs / "b.pdf").write_bytes(make_pdf("Document B"))
    return tmp_path


@pytest.fixture
def config_yaml(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        "lancedb_api_key: key\nhost_override: http://h\nlancedb_region: us-west-2\n"
        "db_uri: db://demos\ntable_prefix: fe_examples_\ngpu: false\npython_version: '3.12'\n"
    )
    return path

"""The example registry: order, uniqueness, import cost, CLI generation."""

from __future__ import annotations

import subprocess
import sys

from fe_examples.examples import all_examples, get_example, iter_steps


def test_registry_order_and_unique_keys() -> None:
    names = [ex.name for ex in all_examples()]
    assert names == [
        "fineweb",
        "images",
        "pdf",
        "text",
        "audio",
        "debugging",
        "openai",
        "video",
    ]
    keys = [step.key for _, step in iter_steps()]
    assert len(keys) == len(set(keys))
    assert get_example("images").step("image-info").requires
    assert [s.key for s in get_example("video").steps] == [
        "ingest-videos",
        "chunk-videos",
        "frame-embed",
    ]


def test_every_step_has_a_console_script() -> None:
    import tomllib
    from pathlib import Path

    scripts = tomllib.loads(Path("pyproject.toml").read_text())["project"]["scripts"]
    for _, step in iter_steps():
        assert step.key in scripts, f"{step.key} missing from [project.scripts]"
        assert (
            scripts[step.key]
            == f"fe_examples.examples.cli:{step.key.replace('-', '_')}"
        )


def test_cli_module_exposes_every_step() -> None:
    from fe_examples.examples import cli

    for _, step in iter_steps():
        assert hasattr(cli, step.key.replace("-", "_"))


def test_registry_import_is_cheap() -> None:
    code = (
        "import sys, fe_examples.examples, fe_examples.examples.cli; "
        "heavy = {m for m in ('torch','transformers','sentence_transformers','open_clip','datasets','openai','matplotlib','tiktoken') if m in sys.modules}; "
        "print(sorted(heavy))"
    )
    out = subprocess.run(  # noqa: S603 - our own interpreter, our own code
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout

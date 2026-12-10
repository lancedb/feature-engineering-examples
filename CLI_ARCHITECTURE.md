# How the CLIs hang together (start here)

Every `uv run <step>` command and every form in the TUI and the Streamlit app
is generated from the same declarative spec. This page explains the path from a spec to a running
command so the generated options stop feeling like magic.

## The one big idea

A step is described **once**, as data:

```python
# fe_examples/examples/images/__init__.py
INFO = Step(
    key="image-info",
    title="Image info",
    description="Struct Function → file_size, width, height, mode.",
    run=info.run,
    requires="run ingest-images first",
    tables=(ingest.TABLE,),
    params=params_from_signature(info.run, help=_HELP),
)
EXAMPLE = Example(name="images", ..., steps=(INGEST, INFO, EMBED, CAPTION))
```

`params_from_signature` reads `run(cfg, *, model_name="", dim=0, ...)` and
produces one `Param` per keyword argument (name, type, default, help). All three
consumers render from that:

- `fe_examples/core/spec.py::build_command` turns it into a `click.Command`;
- the TUI (`fe_examples/tui/forms.py`) turns it into form fields;
- the Streamlit app (`fe_examples/app/views/example.py`) turns it into a form
  per step tab, and lists the example's tables from each step's `tables`.

A step's options are only what changes its result (row counts, models, chunk
sizes, a search query) and paths to your own files. Table and column names are
fixed per example, because each step relies on the names the previous one used;
timeouts come from `config.yaml` (`register_timeout_min`, `refresh_timeout_min`);
polling, write retries, batch sizes and source datasets are constants of the
step.

## What happens when you run a command

```
uv run embed --query-text "a sleepy cat" --gpu
  │
  ├─ pyproject [project.scripts]:  embed = "fe_examples.examples.cli:embed"
  │
  ├─ fe_examples/examples/cli.py: for every (example, step) in the registry,
  │     globals()[step.key.replace("-", "_")] = build_command(example, step)
  │
  ├─ build_command adds the common options
  │     --config PATH   --db-uri TEXT   --log-level TEXT   [--gpu/--no-gpu if step.gpu]
  │   then one option per Param:  --model-name TEXT  --dim INTEGER  --query-text TEXT  ...
  │
  ├─ callback: cfg = resolve_config(config, db_uri, log_level, gpu)
  │     → setup_logging → load_config(path, db_uri_override=, gpu_override=)
  │
  └─ step.run(cfg, model_name="", dim=0, query_text="a sleepy cat", ...)
        → connect(cfg) → add_function_column(...) → logs
```

The TUI runs the very same console script in a subprocess (`_build_argv`
produces `--config/--db-uri/--log-level/--gpu` plus the form values) and streams
its stdout into the log pane. The Streamlit app does the same
(`fe_examples/app/model.py::build_argv`, run by `fe_examples/app/runner.py`), so
a step behaves identically in all three.

## Why the options "just appear"

| You write | You get |
|---|---|
| `rows: int = 2000` | `--rows INTEGER  [default: 2000]` and an int form field |
| `overwrite: bool = True` | `--overwrite/--no-overwrite` and a checkbox |
| `where: str = "token_count > 200"` | `--where TEXT` |
| `bounds={"rows": (1, None)}` in `params_from_signature` | `click.IntRange(1, None)` |
| `Step(gpu=True)` | `--gpu/--no-gpu` (overrides `gpu:` in config), a GPU hint in the TUI and a GPU/CPU choice in the app |
| `help={"rows": "..."}` (usually `COMMON_HELP \| {...}`) | the option's help text |

## The files you actually touch

| Adding… | Touch |
|---|---|
| a parameter to an existing step | the `run()` signature (+ a `help` entry) — nothing else |
| a step | the step module, the example's `__init__.py`, one line in `pyproject.toml` |
| an example | a new subpackage exporting `EXAMPLE`; one import + tuple entry in `fe_examples/examples/__init__.py`; an `EXAMPLE_NAV` entry in `fe_examples/app/model.py` (its section and short name in the app), or `HIDDEN_EXAMPLES` to leave it out |
| an ops tool | `fe_examples/ops/<tool>.py` (typer app going through `ops/_common.py::open_connection`), one line in `pyproject.toml`, a Tools leaf in the TUI, a Tools page in the app (`fe_examples/app/views/tools.py` + `main.py`) |

Removed relative to `geneva-examples`: `--mode` (remote only), and the
`num_cpus/num_gpus/memory/checkpoint_size/task_size/concurrency` knobs (FEv2
sizes jobs on the platform side; the Function only carries a boolean GPU marker).

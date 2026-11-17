"""Step: a one-page PDF report of an ``openai-bulk-embed`` run, from its JSON file.

Works offline: everything comes from the run file the embed step wrote, so a
report can be made (or remade) long after the job, with no cluster or OpenAI
access. :func:`summarize_run` is pure and does the arithmetic;
:func:`render_pdf` lays it out as one matplotlib figure saved as a PDF, which
guarantees a single page. matplotlib is the ``[report]`` extra and is imported
only when rendering.

Every chart shares one time axis, seconds since the job was created, so a
scheduling phase, a batch and a throughput dip line up across panels.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from fe_examples.examples.openai_api import bulk_plan
from fe_examples.examples.openai_api.bulk_embedding import HEADROOM

logger = logging.getLogger(__name__)

# Phase → the group it is drawn in. Scheduling is everything before the first
# split starts; commit is everything after the last split finishes.
PHASE_GROUPS: dict[str, str] = {
    "admission": "scheduling",
    "queue wait": "scheduling",
    "supervisor start": "scheduling",
    "planning": "scheduling",
    "worker launch": "scheduling",
    "worker cold start": "scheduling",
    "dispatch": "scheduling",
    "execution": "execution",
    "publish": "commit",
    "finalize": "commit",
}
GROUP_ORDER = ("scheduling", "execution", "commit")
MAX_BINS = 80

# Reference palette (dataviz skill, light mode): three categorical slots that
# validate all-pairs, plus chart chrome and ink.
COLORS = {
    "scheduling": "#2a78d6",
    "execution": "#eb6834",
    "commit": "#1baf7a",
    "series": "#2a78d6",
    "throttled": "#eb6834",
    "surface": "#fcfcfb",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
}


# --- formatting -----------------------------------------------------------------


def fmt_int(n: Any) -> str:
    return "-" if n is None else f"{int(n):,}"


def fmt_compact(n: Any) -> str:
    """``10.2M`` / ``840K`` / ``512``."""
    if n is None:
        return "-"
    value = float(n)
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= scale:
            return f"{value / scale:.1f}{suffix}".replace(".0" + suffix, suffix)
    return f"{value:,.0f}"


def fmt_duration(seconds: Any) -> str:
    """``850ms`` / ``6.3s`` / ``9m 52s`` / ``1h 4m``."""
    if seconds is None:
        return "-"
    s = float(seconds)
    if s < 1:
        return f"{s * 1000:.0f}ms"
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        minutes, seconds = divmod(round(s), 60)
        return f"{minutes}m {seconds}s"
    hours, minutes = divmod(round(s / 60), 60)
    return f"{hours}h {minutes}m"


def fmt_money(value: Any) -> str:
    if value is None:
        return "-"
    return f"${value:.4f}" if value < 1 else f"${value:,.2f}"


# --- the arithmetic ---------------------------------------------------------------


def _relative(ms: Any, origin: int | None) -> float | None:
    if ms is None or origin is None:
        return None
    return (int(ms) - origin) / 1000


def _throughput(
    batches: list[dict[str, Any]], origin: int
) -> tuple[list[float], list[float], float | None]:
    """Tokens per minute over time, spreading each batch's tokens over its span.

    Returns ``(times_s, tpm, peak_tpm)``; the peak is over a trailing 60 s
    window when the run is that long, else the average over the run.
    """
    spans = [
        (
            (int(b["batch_started_ms"]) - origin) / 1000,
            max(int(b.get("batch_ms") or 0), 1) / 1000,
            int(b.get("batch_tokens") or 0),
        )
        for b in batches
        if b.get("batch_started_ms") is not None
    ]
    spans = [s for s in spans if s[2] > 0]
    if not spans:
        return [], [], None
    start = min(s for s, _, _ in spans)
    end = max(s + d for s, d, _ in spans)
    length = max(end - start, 1.0)
    width = max(length / MAX_BINS, 1.0)
    bins = max(math.ceil(length / width), 1)
    tokens = [0.0] * bins
    for s, d, t in spans:
        first = int((s - start) // width)
        last = min(int((s + d - start) // width), bins - 1)
        for i in range(first, last + 1):
            lo = max(s, start + i * width)
            hi = min(s + d, start + (i + 1) * width)
            if hi > lo:
                tokens[i] += t * (hi - lo) / d
    times = [start + (i + 0.5) * width for i in range(bins)]
    tpm = [t / width * 60 for t in tokens]
    if length >= 60:
        per_window = max(round(60 / width), 1)
        peak = max(
            sum(tokens[i : i + per_window]) * 60 / (per_window * width)
            for i in range(max(bins - per_window + 1, 1))
        )
    else:
        peak = sum(tokens) / length * 60
    return times, tpm, peak


def summarize_run(run: dict[str, Any]) -> dict[str, Any]:
    """Everything :func:`render_pdf` draws, as plain numbers and strings."""
    job = run.get("job") or {}
    summary = job.get("summary") or {}
    origin = job.get("creation_ms") or (run.get("client_timings") or {}).get(
        "submitted_ms"
    )
    content = run.get("content") or {}
    plan = run.get("plan") or {}
    params = run.get("params") or {}
    cluster = run.get("cluster") or {}
    batches = run.get("batches") or []
    rate = run.get("rate_limits") or {}
    tokens = content.get("tokens") or {}
    statuses = content.get("status_counts") or {}
    table = run.get("table") or {}

    phases: list[dict[str, Any]] = []
    for p in job.get("scheduling") or []:
        phases.append(
            {
                "phase": p["phase"],
                "group": PHASE_GROUPS.get(p["phase"], "scheduling"),
                "start_s": _relative(p["start_ms"], origin) or 0.0,
                "seconds": float(p["seconds"]),
            }
        )
    first_split = summary.get("first_split_started_at_millis")
    finished = summary.get("finished_at_millis")
    scheduling_s = _relative(first_split, origin)
    job_s = _relative(finished, origin)
    execution_s = None
    if first_split and summary.get("last_split_finished_at_millis"):
        execution_s = (summary["last_split_finished_at_millis"] - first_split) / 1000

    instances = sorted({b.get("instance") or "?" for b in batches})
    bars: list[dict[str, Any]] = []
    for b in batches:
        start = _relative(b.get("batch_started_ms"), origin)
        if start is None:
            continue
        seconds = int(b.get("batch_ms") or 0) / 1000
        bars.append(
            {
                "instance": b.get("instance") or "?",
                "start_s": start,
                "seconds": seconds,
                "wait_s": min(int(b.get("batch_wait_ms") or 0) / 1000, seconds),
                "rows": int(b.get("batch_rows") or 0),
                "tokens": int(b.get("batch_tokens") or 0),
            }
        )
    times, tpm, peak = (
        _throughput(batches, int(origin)) if origin is not None else ([], [], None)
    )
    ends = [p["start_s"] + p["seconds"] for p in phases]
    ends += [b["start_s"] + b["seconds"] for b in bars]
    time_max = max(ends, default=None)
    limit = rate.get("learned_tpm") or plan.get("account_tpm")
    embedded = sum(n for s, n in statuses.items() if s in ("ok", "truncated"))
    total_rows = sum(statuses.values())
    not_embedded = ", ".join(
        f"{n} {s}" for s, n in statuses.items() if s not in ("ok", "truncated") and n
    )
    batch_ms = [int(b.get("batch_ms") or 0) for b in batches]
    # A call's wait is summed over its request threads, so it can exceed the
    # call's own duration: cap it there, as the Gantt bars do.
    wait_ms = sum(
        min(int(b.get("batch_wait_ms") or 0), int(b.get("batch_ms") or 0))
        for b in batches
    )
    estimate = run.get("estimate") or {}
    est_cost = estimate.get("cost_usd")

    kpis = [
        (
            "Rows embedded",
            fmt_int(embedded),
            f"of {fmt_int(total_rows)}"
            + (f" · {not_embedded}" if not_embedded else ""),
        ),
        (
            "Tokens sent",
            fmt_compact(content.get("tokens_sent")),
            f"cl100k · mean {fmt_int(tokens.get('mean'))}/row",
        ),
        (
            "Cost",
            fmt_money(content.get("cost_usd")),
            f"estimate {fmt_money(est_cost)}" if est_cost is not None else "",
        ),
        (
            "Job duration",
            fmt_duration(job_s),
            f"predicted {fmt_duration(plan.get('predicted_s'))}",
        ),
        ("Scheduling", fmt_duration(scheduling_s), "creation → first split"),
        (
            "Peak throughput",
            f"{fmt_compact(peak)} TPM" if peak else "-",
            f"limit {fmt_compact(limit)} TPM" if limit else "",
        ),
        (
            "Retries",
            fmt_int(rate.get("retries")),
            f"throttled {wait_ms / max(sum(batch_ms), 1):.0%} of batch time"
            if batch_ms
            else "",
        ),
    ]

    rows_per = [int(b.get("batch_rows") or 0) for b in batches]
    tokens_per = [int(b.get("batch_tokens") or 0) for b in batches]
    requests_per = [int(b.get("batch_requests") or 0) for b in batches]
    pct = bulk_plan.percentile
    stats_rows = [
        ("Function calls (batches)", fmt_int(len(batches))),
        (
            "Rows per call p50 / max",
            f"{fmt_int(pct(rows_per, 0.5))} / {fmt_int(max(rows_per, default=None))}",
        ),
        ("Tokens per call p50", fmt_compact(pct(tokens_per, 0.5))),
        (
            "Requests per call p50 / all",
            f"{fmt_int(pct(requests_per, 0.5))} / {fmt_int(rate.get('requests'))}",
        ),
        (
            "Call p50/p95/max",
            " / ".join(
                fmt_duration(v / 1000 if v is not None else None)
                for v in (
                    pct(batch_ms, 0.5),
                    pct(batch_ms, 0.95),
                    max(batch_ms, default=None),
                )
            ).replace(" ", ""),
        ),
        (
            "Server p50/p95",
            "/".join(
                fmt_duration(summary[k] / 1000 if summary.get(k) is not None else None)
                for k in ("batch_latency_p50_millis", "batch_latency_p95_millis")
            ).replace(" ", ""),
        ),
        (
            "Splits · workers · procs",
            f"{fmt_int(summary.get('splits'))} · {fmt_int(summary.get('workers_launched'))}"
            f" · {fmt_int(job.get('executor_processes'))}",
        ),
        (
            "Instances planned / seen",
            f"{fmt_int(plan.get('instances'))} / {fmt_int(len(instances))}",
        ),
        ("Batch size requested", fmt_int(plan.get("batch_size"))),
        ("Execution window", fmt_duration(execution_s)),
        (
            "Min remaining tokens",
            fmt_compact(rate.get("min_remaining_tokens")),
        ),
    ]

    neighbours = content.get("neighbours") or []
    neighbour = ""
    if len(neighbours) > 1:
        hit = neighbours[1]
        text = bulk_plan.preview(hit.get(params.get("input_column") or "text"), 110)
        distance = hit.get("_distance")
        neighbour = f"Nearest neighbour of row 0: “{text}”" + (
            f" (distance {distance:.3f})" if isinstance(distance, (int, float)) else ""
        )
    versions = run.get("versions") or {}
    norms = content.get("norms") or {}
    footer = [
        "Status: "
        + (", ".join(f"{s} {fmt_int(n)}" for s, n in statuses.items()) or "-")
        + f" · vector norms {norms.get('min') or 0:.3f}–{norms.get('max') or 0:.3f}"
        f" over {fmt_int(norms.get('sampled'))} sampled",
        neighbour,
        f"Job {job.get('job_id') or '-'} · "
        f"{(run.get('refresh') or {}).get('function') or '-'} · "
        f"table version {fmt_int(table.get('version'))} · lancedb "
        f"{versions.get('lancedb', '-')} · worker {versions.get('worker_openai', '-')}, "
        f"{versions.get('worker_tiktoken', '-')}",
    ]
    generated = str(run.get("generated_at") or "")
    try:
        generated = datetime.fromisoformat(generated).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        pass
    subtitle = (
        f"{params.get('model') or '-'} · {fmt_int(total_rows)} rows of "
        f"{table.get('name') or '-'} · {generated} · cluster {fmt_int(cluster.get('workers'))}"
        f" workers ({cluster.get('source') or '-'}) · "
        f"{fmt_int(plan.get('instances'))} planned instances at "
        f"{fmt_compact(plan.get('share_tpm'))} TPM each"
    )
    return {
        "title": "OpenAI bulk embeddings: run report",
        "subtitle": subtitle,
        "kpis": kpis,
        "phases": phases,
        "bars": bars,
        "instances": instances,
        "time_max": time_max,
        "throughput": {
            "t_s": times,
            "tpm": tpm,
            "limit_tpm": limit,
            "planned_tpm": limit * HEADROOM if limit else None,
            "peak_tpm": peak,
        },
        "tokens": tokens,
        "stats_rows": stats_rows,
        "footer": [line for line in footer if line],
    }


# --- the page -----------------------------------------------------------------------


def _style_axis(ax: Any, title: str) -> None:
    ax.set_facecolor(COLORS["surface"])
    ax.set_title(
        title, loc="left", fontsize=9, color=COLORS["ink"], pad=12, weight="bold"
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["axis"])
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(colors=COLORS["muted"], labelsize=7, length=0)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    ax.set_axisbelow(True)


def _legend(ax: Any, handles: list) -> None:
    """A one-row legend above the plot's right edge, clear of the marks."""
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=len(handles),
        fontsize=6.3,
        frameon=False,
        labelcolor=COLORS["ink2"],
        handlelength=1.0,
        columnspacing=1.0,
        borderaxespad=0.2,
    )


def _empty(ax: Any, message: str) -> None:
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=8,
        color=COLORS["muted"],
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _phases(ax: Any, phases: list[dict[str, Any]]) -> None:
    _style_axis(ax, "Job timeline (s since job created)")
    if not phases:
        _empty(ax, "no job timeline recorded")
        return
    labels = [p["phase"] for p in phases]
    y = list(range(len(phases)))[::-1]
    ax.barh(
        y,
        [max(p["seconds"], 0.001) for p in phases],
        left=[p["start_s"] for p in phases],
        height=0.6,
        color=[COLORS[p["group"]] for p in phases],
        edgecolor=COLORS["surface"],
        linewidth=1,
    )
    end = max(p["start_s"] + p["seconds"] for p in phases)
    for yi, p in zip(y, phases, strict=True):
        ax.text(
            p["start_s"] + p["seconds"] + end * 0.01,
            yi,
            fmt_duration(p["seconds"]),
            va="center",
            fontsize=6.5,
            color=COLORS["ink2"],
        )
    ax.set_yticks(y, labels, fontsize=7, color=COLORS["ink2"])
    ax.set_xlim(0, end * 1.08)
    from matplotlib.patches import Patch

    present = [g for g in GROUP_ORDER if any(p["group"] == g for p in phases)]
    _legend(ax, [Patch(color=COLORS[g], label=g) for g in present])


def short_instance(name: str) -> str:
    """``function-worker-…-3-h8xm2/1-ab12cd`` → ``h8xm2/ab12cd``: pod suffix and instance tag."""
    host, _, process = str(name).partition("/")
    return f"{host.rsplit('-', 1)[-1][-6:]}/{process.rsplit('-', 1)[-1][-6:]}"


def _gantt(ax: Any, bars: list[dict[str, Any]], instances: list[str]) -> None:
    _style_axis(ax, "Function calls per instance (s)")
    if not bars:
        _empty(ax, "no batches recorded")
        return
    index = {name: i for i, name in enumerate(instances)}
    height = 0.6 if len(instances) <= 12 else 0.8
    for b in bars:
        y = index[b["instance"]]
        if b["wait_s"] > 0:
            ax.barh(
                y,
                b["wait_s"],
                left=b["start_s"],
                height=height,
                color=COLORS["throttled"],
                edgecolor=COLORS["surface"],
                linewidth=0.8,
            )
        ax.barh(
            y,
            max(b["seconds"] - b["wait_s"], 0.001),
            left=b["start_s"] + b["wait_s"],
            height=height,
            color=COLORS["series"],
            edgecolor=COLORS["surface"],
            linewidth=0.8,
        )
    short = [short_instance(name) for name in instances]
    if len(instances) <= 24:
        ax.set_yticks(range(len(instances)), short, fontsize=6, color=COLORS["ink2"])
    else:
        ax.set_yticks([])
        ax.set_ylabel(f"{len(instances)} instances", fontsize=7, color=COLORS["ink2"])
    ax.invert_yaxis()
    from matplotlib.patches import Patch

    _legend(
        ax,
        [
            Patch(color=COLORS["series"], label="tokenize + requests"),
            Patch(color=COLORS["throttled"], label="rate-limit wait (total, first)"),
        ],
    )


def _throughput_chart(ax: Any, tp: dict[str, Any]) -> None:
    _style_axis(ax, "Tokens per minute (s since job created)")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5)
    if not tp["t_s"]:
        _empty(ax, "no tokens sent")
        return
    ax.fill_between(
        tp["t_s"], tp["tpm"], color=COLORS["series"], alpha=0.1, linewidth=0
    )
    ax.plot(tp["t_s"], tp["tpm"], color=COLORS["series"], linewidth=1.4)
    top = max(tp["tpm"])
    for value, label, va in (
        (tp.get("limit_tpm"), "account limit", "bottom"),
        (tp.get("planned_tpm"), f"planned ({HEADROOM:.0%})", "top"),
    ):
        if value:
            ax.axhline(value, color=COLORS["muted"], linewidth=0.7)
            ax.text(
                0.995,
                value,
                f"{label} {fmt_compact(value)} ",
                va=va,
                ha="right",
                fontsize=6.3,
                color=COLORS["ink2"],
                transform=ax.get_yaxis_transform(),
            )
            top = max(top, value)
    ax.set_ylim(0, top * 1.15)
    from matplotlib.ticker import FuncFormatter

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: fmt_compact(v)))


def _histogram(ax: Any, tokens: dict[str, Any]) -> None:
    _style_axis(ax, "Tokens per row (cl100k)")
    ax.text(
        0.0,
        1.0,
        f"p50 {fmt_int(tokens.get('p50'))} · p95 {fmt_int(tokens.get('p95'))}"
        f" · max {fmt_int(tokens.get('max'))}",
        transform=ax.transAxes,
        va="bottom",
        fontsize=6.3,
        color=COLORS["ink2"],
    )
    hist = tokens.get("histogram") or {}
    edges, counts = hist.get("edges") or [], hist.get("counts") or []
    if not counts:
        _empty(ax, "no token counts")
        return
    widths = [edges[i + 1] - edges[i] for i in range(len(counts))]
    ax.bar(
        edges[:-1],
        counts,
        width=widths,
        align="edge",
        color=COLORS["series"],
        edgecolor=COLORS["surface"],
        linewidth=0.8,
    )
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5)


def _stats(ax: Any, rows: list[tuple[str, str]]) -> None:
    ax.axis("off")
    ax.set_title(
        "Batches and scheduling",
        loc="left",
        fontsize=9,
        color=COLORS["ink"],
        weight="bold",
    )
    step = 1 / (len(rows) + 0.5)
    for i, (label, value) in enumerate(rows):
        y = 1 - (i + 0.8) * step
        ax.text(0, y, label, fontsize=6.8, color=COLORS["ink2"], transform=ax.transAxes)
        ax.text(
            1,
            y,
            value,
            fontsize=6.8,
            color=COLORS["ink"],
            ha="right",
            transform=ax.transAxes,
        )
        ax.plot(
            [0, 1],
            [y - step * 0.3] * 2,
            color=COLORS["grid"],
            linewidth=0.4,
            transform=ax.transAxes,
        )


def render_pdf(summary: dict[str, Any], path: Path) -> Path:
    """Draw ``summary`` on one Letter-landscape page and save it as ``path``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 8.5), facecolor=COLORS["surface"])
    grid = fig.add_gridspec(
        4,
        4,
        height_ratios=[0.55, 2.1, 2.1, 0.45],
        width_ratios=[1, 1, 0.9, 1.1],
        hspace=0.62,
        wspace=0.42,
        left=0.105,
        right=0.97,
        top=0.88,
        bottom=0.06,
    )
    fig.text(
        0.04, 0.955, summary["title"], fontsize=15, weight="bold", color=COLORS["ink"]
    )
    fig.text(0.04, 0.928, summary["subtitle"], fontsize=8, color=COLORS["ink2"])

    tiles = fig.add_subplot(grid[0, :])
    tiles.axis("off")
    box = tiles.get_position()
    tiles.set_position((0.04, box.y0, 0.93, box.height))
    count = len(summary["kpis"])
    for i, (label, value, note) in enumerate(summary["kpis"]):
        x = i / count
        tiles.text(x, 0.95, label, fontsize=7, color=COLORS["muted"], va="top")
        tiles.text(
            x, 0.6, value, fontsize=14, color=COLORS["ink"], va="top", weight="bold"
        )
        tiles.text(x, 0.08, note, fontsize=6.3, color=COLORS["ink2"], va="top")

    timeline = fig.add_subplot(grid[1, :2])
    throughput = fig.add_subplot(grid[1, 2:])
    calls = fig.add_subplot(grid[2, :2])
    _phases(timeline, summary["phases"])
    _throughput_chart(throughput, summary["throughput"])
    _gantt(calls, summary["bars"], summary["instances"])
    if summary.get("time_max"):
        # One time axis for all three, so a phase, a call and a dip line up.
        for ax in (timeline, throughput, calls):
            if ax.has_data():
                ax.set_xlim(0, summary["time_max"] * 1.08)
    _histogram(fig.add_subplot(grid[2, 2]), summary["tokens"])
    _stats(fig.add_subplot(grid[2, 3]), summary["stats_rows"])

    foot = fig.add_subplot(grid[3, :])
    foot.axis("off")
    box = foot.get_position()
    foot.set_position((0.04, box.y0, 0.93, box.height))
    for i, line in enumerate(summary["footer"]):
        foot.text(0, 0.9 - i * 0.38, line, fontsize=6.5, color=COLORS["ink2"], va="top")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", facecolor=COLORS["surface"])
    plt.close(fig)
    return path


def report_run(
    cfg: Any,
    *,
    run_json: str = "",
    report_dir: str = bulk_plan.REPORT_DIR_DEFAULT,
    out_pdf: str = "",
) -> None:
    """Render ``run_json`` (blank = the newest run in ``report_dir``) to a one-page PDF."""
    source = Path(run_json) if run_json else bulk_plan.latest_run(Path(report_dir))
    if source is None:
        raise FileNotFoundError(
            f"no run files in {report_dir}; run openai-bulk-embed first or pass --run-json"
        )
    run = bulk_plan.read_json(source)
    target = Path(out_pdf) if out_pdf else source.with_suffix(".pdf")
    render_pdf(summarize_run(run), target)
    logger.info("report -> %s", target)

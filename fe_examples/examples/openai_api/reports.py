"""What the OpenAI steps check their output against. Pure: no lancedb, no openai.

Each takes rows as dicts and skips values that are missing or not numbers, so
a partly filled table still reports on what it has.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence

# Confidence bands for calibration: an answer given with 0.9 confidence should
# be right about 90% of the time.
BANDS: tuple[tuple[float, float], ...] = (
    (0.0, 0.5),
    (0.5, 0.7),
    (0.7, 0.9),
    (0.9, 1.0001),
)


def as_float(value: object) -> float | None:
    """A finite float, or ``None`` for NULL, NaN and non-numbers."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def accuracy_by_band(
    rows: Iterable[dict], *, truth: str, predicted: str, confidence: str
) -> tuple[float | None, list[tuple[str, int, float | None]]]:
    """Overall accuracy and ``(band, rows, accuracy)`` per confidence band.

    Rows without a prediction or a numeric confidence are left out.
    """
    scored = []
    for row in rows:
        conf = as_float(row.get(confidence))
        guess = row.get(predicted)
        if conf is None or not guess:
            continue
        scored.append((conf, str(guess) == str(row.get(truth))))
    overall = sum(ok for _, ok in scored) / len(scored) if scored else None
    bands = []
    for low, high in BANDS:
        hits = [ok for conf, ok in scored if low <= conf < high]
        label = f"{low:.1f}-{min(high, 1.0):.1f}"
        bands.append((label, len(hits), sum(hits) / len(hits) if hits else None))
    return overall, bands


def _ranks(values: Sequence[float]) -> list[float]:
    """Average ranks, so ties share a rank (Spearman's convention)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(rows: Iterable[dict], x: str, y: str) -> tuple[float | None, int]:
    """Spearman rank correlation of columns ``x`` and ``y``, and the rows it used."""
    pairs = [
        (a, b)
        for row in rows
        if (a := as_float(row.get(x))) is not None
        and (b := as_float(row.get(y))) is not None
    ]
    if len(pairs) < 3:
        return None, len(pairs)
    rx = _ranks([a for a, _ in pairs])
    ry = _ranks([b for _, b in pairs])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None, len(pairs)
    return cov / math.sqrt(vx * vy), len(pairs)


def flagged_by_category(rows: Iterable[dict]) -> tuple[int, int, list[tuple[str, int]]]:
    """``(scored rows, flagged rows, [(top category, flagged rows)])``, most first."""
    scored = flagged = 0
    by_category: Counter[str] = Counter()
    for row in rows:
        if row.get("mod_status") != "ok":
            continue
        scored += 1
        if row.get("mod_flagged") is True:
            flagged += 1
            by_category[str(row.get("mod_top_category") or "?")] += 1
    return scored, flagged, by_category.most_common()


def status_counts(rows: Iterable[dict], column: str = "status") -> dict[str, int]:
    """How many rows have each status: ``ok``, ``empty``, ``rejected``, ``refused:...``."""
    return dict(Counter(str(row.get(column)) for row in rows))


def mean(rows: Iterable[dict], column: str) -> float | None:
    values = [v for row in rows if (v := as_float(row.get(column))) is not None]
    return sum(values) / len(values) if values else None

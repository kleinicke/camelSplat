"""Repeated runs: the spread of a result over seeds, so one lucky or unlucky run is not read as a change."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

__all__ = ["load_results", "summarize"]

_RUN_KEYS = ("train_seconds", "peak_memory_gb", "gaussians")


def load_results(paths: Iterable[str | Path]) -> list[dict]:
    """The `result.json` of each path: the file itself, or every one below a directory."""
    results = []
    for path in map(Path, paths):
        files = sorted(path.rglob("result.json")) if path.is_dir() else [path]
        results += [json.loads(file.read_text()) for file in files]
    return results


def _stats(values: list[float]) -> dict[str, float]:
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {"mean": mean, "std": std, "min": min(values), "max": max(values), "n": n}


def summarize(results: Iterable[Mapping]) -> dict[str, dict[str, float]]:
    """Mean, sample standard deviation, min and max of every metric and of time, memory and size over the runs.

    A quantity missing from some runs is summarized over the runs that have it (`n` says how many).
    """
    values: dict[str, list[float]] = {}
    for result in results:
        numbers = {**result.get("metrics", {}), **{k: result.get(k) for k in _RUN_KEYS}}
        for key, value in numbers.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                values.setdefault(key, []).append(float(value))
    return {key: _stats(v) for key, v in values.items()}


def format_summary(summary: Mapping[str, Mapping[str, float]]) -> str:
    """One line per quantity: `name  mean ± std  [min, max]  n`."""
    width = max((len(k) for k in summary), default=0)
    lines = []
    for key, s in summary.items():
        lines.append(f"{key:<{width}}  {s['mean']:.4g} ± {s['std']:.2g}  [{s['min']:.4g}, {s['max']:.4g}]  n={s['n']}")
    return "\n".join(lines)

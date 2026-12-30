"""A benchmark table: the same recipe on several scenes, each repeated, with the spread per scene and overall."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

from camelsplat.eval.repeat import summarize

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

__all__ = ["fill_flags", "format_table", "scene_table"]

_RUN_KEYS = ("train_seconds", "peak_memory_gb", "gaussians")


def fill_flags(flags: Sequence[str], scene: Path) -> list[str]:
    """`flags` for one scene: `{name}` is the scene directory's name, `{number}` the digits in it (`scan24`: 24).

    Raises:
        ValueError: `{number}` is used and the name has no digits.
    """
    name = scene.name
    digits = re.search(r"\d+", name)
    out = []
    for flag in flags:
        if "{number}" in flag and digits is None:
            msg = f"{flag!r}: the scene name {name!r} has no number"
            raise ValueError(msg)
        out.append(flag.replace("{name}", name).replace("{number}", str(int(digits.group())) if digits else ""))
    return out


def _values(results: Sequence[Mapping], key: str) -> list[float]:
    found = []
    for result in results:
        value = result.get("metrics", {}).get(key, result.get(key) if key in _RUN_KEYS else None)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            found.append(float(value))
    return found


def scene_table(runs: Mapping[str, Sequence[Mapping]]) -> dict[str, dict[str, dict[str, float]]]:
    """Per scene the summary of its runs (`camelsplat.eval.repeat.summarize`), and under `"mean"` the table's own row.

    The row `"mean"` holds, per quantity every scene has, the mean over the scenes of their means. Its `std` is the
    spread of that table mean between the repeats (run `k` of every scene forms table `k`), which is what tells a
    changed recipe from a lucky seed; it is `0` with one run per scene, and `n` is the number of complete tables.
    A scene without runs is left out of the table.
    """
    table = {scene: summarize(results) for scene, results in runs.items() if results}
    if not table:
        return {}
    shared = set.intersection(*(set(summary) for summary in table.values()))
    order = [key for key in next(iter(table.values())) if key in shared]
    mean: dict[str, dict[str, float]] = {}
    for key in order:
        per_scene = [_values(runs[scene], key) for scene in table]
        repeats = min(len(values) for values in per_scene)
        tables = [sum(values[k] for values in per_scene) / len(per_scene) for k in range(repeats)]
        centre = sum(summary[key]["mean"] for summary in table.values()) / len(table)
        spread = 0.0
        if repeats > 1:
            m = sum(tables) / repeats
            spread = math.sqrt(sum((t - m) ** 2 for t in tables) / (repeats - 1))
        mean[key] = {"mean": centre, "std": spread, "min": min(tables), "max": max(tables), "n": repeats}
    return {**table, "mean": mean}


def format_table(table: Mapping[str, Mapping[str, Mapping[str, float]]], metrics: Sequence[str] | None = None) -> str:
    """The table as Markdown: one row per scene, `mean ± std` per quantity (all shared ones unless `metrics`)."""
    if not table:
        return "no results"
    keys = list(metrics) if metrics else list(table["mean"])
    lines = ["| scene | " + " | ".join(keys) + " | runs |", "|---|" + "---|" * (len(keys) + 1)]
    for scene, summary in table.items():
        cells = []
        for key in keys:
            s = summary.get(key)
            cells.append("" if s is None else f"{s['mean']:.4g} ± {s['std']:.2g}")
        runs = max((int(s["n"]) for s in summary.values()), default=0)
        label = f"**{scene}**" if scene == "mean" else scene
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {runs} |")
    return "\n".join(lines)

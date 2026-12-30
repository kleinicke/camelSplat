"""Repeated runs: summary statistics and `camelsplat train --repeat`."""

import json
import math
from pathlib import Path

import pytest

from camelsplat.cli import main
from camelsplat.eval.repeat import format_summary, load_results, summarize


def test_summarize_mean_and_sample_std() -> None:
    runs = [
        {"metrics": {"psnr": 25.0, "chamfer": float("nan")}, "train_seconds": 10, "peak_memory_gb": None},
        {"metrics": {"psnr": 27.0}, "train_seconds": 14, "gaussians": 5},
    ]
    s = summarize(runs)
    assert s["psnr"]["mean"] == 26.0
    assert math.isclose(s["psnr"]["std"], math.sqrt(2))
    assert s["train_seconds"]["min"] == 10
    assert s["gaussians"]["n"] == 1
    assert s["gaussians"]["std"] == 0.0
    assert "chamfer" not in s  # NaN is no measurement
    assert "peak_memory_gb" not in s
    assert "26 ± 1.4  [25, 27]  n=2" in format_summary(s)


def test_load_results_searches_directories(tmp_path: Path) -> None:
    for seed in (0, 1):
        (tmp_path / f"seed-{seed}").mkdir()
        (tmp_path / f"seed-{seed}" / "result.json").write_text(json.dumps({"seed": seed}))
    assert [r["seed"] for r in load_results([tmp_path])] == [0, 1]
    assert load_results([tmp_path / "seed-1" / "result.json"]) == [{"seed": 1}]


@pytest.mark.slow
def test_cli_repeat(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = "train --synthetic --steps 5 --device cpu --repeat 2 --seed 3 --out"
    main([*args.split(), str(tmp_path)])
    assert [json.loads((tmp_path / f"seed-{s}" / "result.json").read_text())["seed"] for s in (3, 4)] == [3, 4]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["psnr"]["n"] == 2
    capsys.readouterr()
    main(["summary", str(tmp_path)])
    assert "psnr" in capsys.readouterr().out

"""Benchmark tables: several scenes with one recipe, `camelsplat scenes`."""

import argparse
import json
import math
from pathlib import Path

import pytest

from camelsplat import cli
from camelsplat.eval.table import fill_flags, format_table, scene_table


def _run(chamfer: float, seconds: float = 10.0) -> dict:
    return {"metrics": {"chamfer": chamfer}, "train_seconds": seconds}


def test_fill_flags_names_and_numbers() -> None:
    flags = ["--seed", "{number}", "--recipe", "recipes/{name}.py:tuned", "--mip"]
    assert fill_flags(flags, Path("/data/room024")) == ["--seed", "24", "--recipe", "recipes/room024.py:tuned", "--mip"]
    assert fill_flags(["--out-tag", "{name}"], Path("garden")) == ["--out-tag", "garden"]
    with pytest.raises(ValueError, match="no number"):
        fill_flags(["{number}"], Path("garden"))


def test_scene_table_spread_is_between_repeats_of_the_whole_table() -> None:
    runs = {"scan1": [_run(1.0), _run(3.0)], "scan2": [_run(2.0), _run(2.0)], "empty": []}
    table = scene_table(runs)
    assert list(table) == ["scan1", "scan2", "mean"]
    assert table["scan1"]["chamfer"]["mean"] == 2.0
    mean = table["mean"]["chamfer"]
    assert mean["mean"] == 2.0
    assert mean["n"] == 2
    assert (mean["min"], mean["max"]) == (1.5, 2.5)  # table 0: (1 + 2) / 2, table 1: (3 + 2) / 2
    assert math.isclose(mean["std"], math.sqrt(0.5))
    text = format_table(table, ["chamfer"])
    assert "| scan1 | 2 ± 1.4 | 2 |" in text
    assert "| **mean** | 2 ± 0.71 | 2 |" in text


def test_scene_table_keeps_shared_quantities_only() -> None:
    table = scene_table({"a": [{"metrics": {"psnr": 30.0, "chamfer": 1.0}}], "b": [{"metrics": {"psnr": 20.0}}]})
    assert list(table["mean"]) == ["psnr"]
    assert table["mean"]["psnr"] == {"mean": 25.0, "std": 0.0, "min": 25.0, "max": 25.0, "n": 1}
    assert scene_table({}) == {}
    assert format_table({}) == "no results"


def test_a_scene_without_a_result_is_named_next_to_the_mean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def train(args: argparse.Namespace) -> None:
        if args.budget == 7:
            msg = "out of memory"
            raise RuntimeError(msg)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "result.json").write_text(json.dumps(_run(1.0)))

    monkeypatch.setattr(cli, "_train", train)
    flags = ["--device", "cpu", "--budget", "{number}"]
    with pytest.raises(SystemExit):
        cli.main(["scenes", str(tmp_path), "/d/scan5", "/d/scan7", "--keep-going", "--", *flags])
    assert "not in the mean: scan7" in (tmp_path / "table.md").read_text()


def test_two_scenes_of_one_name_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """They would share a folder, and the second would be given the first one's result."""
    monkeypatch.setattr(cli, "_train", lambda _: None)
    with pytest.raises(SystemExit, match="scan24"):
        cli.main(["scenes", str(tmp_path), "/a/scan24", "/b/scan24"])


def test_a_single_run_from_before_is_not_one_of_the_repeats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def train(args: argparse.Namespace) -> None:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "result.json").write_text(json.dumps({"metrics": {"psnr": args.budget}, "scene": "garden"}))

    monkeypatch.setattr(cli, "_train", train)
    single = ["scenes", str(tmp_path), "/d/garden", "--", "--device", "cpu", "--budget", "7"]
    cli.main(single)
    cli.main([*single[:3], "--repeat", "3", "--", "--device", "cpu", "--budget", "9"])
    psnr = json.loads((tmp_path / "table.json").read_text())["table"]["garden"]["psnr"]
    assert (psnr["n"], psnr["mean"]) == (3, 9)
    cli.main(single)
    assert json.loads((tmp_path / "table.json").read_text())["table"]["garden"]["psnr"]["mean"] == 7


def test_cli_scenes_runs_each_scene_and_continues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int, int | None]] = []

    def train(args: argparse.Namespace) -> None:
        calls.append((Path(args.scene).name, args.seed, args.budget))
        if args.budget == 7 and args.seed == 1:
            msg = "out of memory"
            raise RuntimeError(msg)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        result = {"metrics": {"chamfer": args.budget + args.seed}, "train_seconds": 1.0, "seed": args.seed}
        (Path(args.out) / "result.json").write_text(json.dumps(result))

    monkeypatch.setattr(cli, "_train", train)
    out = tmp_path / "out"
    flags = ["--device", "cpu", "--budget", "{number}"]
    command = ["scenes", str(out), "/d/scan5", "/d/scan7", "--repeat", "2", "--keep-going", "--", *flags]
    with pytest.raises(SystemExit, match="failed: scan7"):
        cli.main(command)
    assert calls == [("scan5", 0, 5), ("scan5", 1, 5), ("scan7", 0, 7), ("scan7", 1, 7)]
    saved = json.loads((out / "table.json").read_text())
    assert saved["table"]["scan5"]["chamfer"]["mean"] == 5.5
    assert saved["table"]["mean"]["chamfer"]["n"] == 1  # scan7 has one run only
    assert "scan7" in saved["failed"]
    assert "| scan5 | 5.5 ± 0.71 |" in (out / "table.md").read_text()

    calls.clear()
    with pytest.raises(SystemExit):
        cli.main(command)
    assert calls == [("scan7", 1, 7)]  # finished runs are kept

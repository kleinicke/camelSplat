"""`camelsplat train` with `--checkpoint-every` / `--resume` and `--recipe`; runs that cannot start say so in a line."""

import argparse
import json
import re
import sys
from pathlib import Path

import pytest
import torch

from camelsplat import _kernels, cli
from camelsplat.cli import main
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.eval.protocols import evaluate
from camelsplat.io import load
from camelsplat.scene.gaussians import Gaussians
from camelsplat.train.mcmc import MCMCStrategy
from camelsplat.train.refine import PoseRefinement

FLAGS = ["train", "--synthetic", "--steps", "40", "--device", "cpu", "--checkpoint-every", "20", "--log-every", "1000"]


def _stop(*_args: object, **_kwargs: object) -> None:
    raise KeyboardInterrupt


def test_a_resumed_run_ends_like_an_uninterrupted_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    whole, stopped = tmp_path / "whole", tmp_path / "stopped"
    main([*FLAGS, "--out", str(whole)])
    assert not (whole / "checkpoint.pt").exists()  # removed with the result written
    assert json.loads((whole / "result.json").read_text())["resumed_at"] is None

    with monkeypatch.context() as patch:  # a run that dies after its last checkpoint
        patch.setattr(cli, "save", _stop)
        with pytest.raises(SystemExit, match="130"):
            main([*FLAGS, "--out", str(stopped)])
    assert (stopped / "checkpoint.pt").exists()
    said = capsys.readouterr().err.splitlines()[-1]
    assert said == f"stopped; the same command with --resume goes on from {stopped / 'checkpoint.pt'}"
    assert not (stopped / "result.json").exists()

    main([*FLAGS, "--out", str(stopped), "--resume"])
    result = json.loads((stopped / "result.json").read_text())
    assert result["resumed_at"] == 20
    assert result["train_seconds"] > 0
    assert (stopped / "gaussians.ply").read_bytes() == (whole / "gaussians.ply").read_bytes()
    assert not (stopped / "checkpoint.pt").exists()

    monkeypatch.setattr(cli, "_memory", _stop)  # called when the run is set up
    capsys.readouterr()
    main([*FLAGS, "--out", str(stopped), "--resume"])  # once more: finished is finished
    assert f"{stopped} holds the result of a finished run: nothing to resume" in capsys.readouterr().out
    main([*FLAGS, "--out", str(stopped), "--skip-done"])
    with pytest.raises(SystemExit, match="130"):
        main([*FLAGS, "--out", str(stopped)])
    out, err = capsys.readouterr()
    assert out.endswith(f"the result in {stopped} will be replaced\n")
    assert err.startswith("stopped, with no checkpoint to go on from: --checkpoint-every N")


def test_resume_without_a_checkpoint_starts_from_the_beginning(tmp_path: Path) -> None:
    main([*FLAGS, "--out", str(tmp_path), "--resume"])
    assert json.loads((tmp_path / "result.json").read_text())["resumed_at"] is None


def test_resume_with_other_settings_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The result would name settings that most of the run did not have."""
    with monkeypatch.context() as patch:
        patch.setattr(cli, "save", _stop)
        with pytest.raises(SystemExit, match="130"):
            main([*FLAGS, "--out", str(tmp_path)])
    resume = [*FLAGS, "--out", str(tmp_path), "--resume"]
    with pytest.raises(SystemExit, match=r"steps 40, now 60; .*BudgetStrategy\(.*, now MCMCStrategy\("):
        main([*resume, "--steps", "60", "--strategy", "mcmc"])
    with pytest.raises(SystemExit, match=r"other settings \(strategy .*budget=1000000.*, now .*budget=500000"):
        main([*resume, "--budget", "500000"])
    with pytest.raises(SystemExit, match=r"its options: \['Average'\], here: \['Mip3DFilter', 'Average'\]"):
        main([*resume, "--mip"])


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--steps", "-5"], "argument --steps: -5 is not a whole number from 1"),
        (["--budget", "1e6"], "argument --budget: 1e6 is not a whole number from 1"),
        (["--downscale", "0"], "argument --downscale: 0 is not a whole number from 1"),
        (["--dropout", "10"], "argument --dropout: 10 is not a share, from 0 to below 1"),
        (["--views", "1,b"], "argument --views: 1,b is not a list like 23,24,33"),
        (["--stepz=5"], "unrecognized arguments: --stepz=5"),
        ([], "give a scene directory or --synthetic"),
    ],
)
def test_a_wrong_option_comes_with_the_usage_of_its_command(
    flags: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="2"):
        main(["train", *(["--synthetic"] if flags else []), "--device", "cpu", *flags])
    said = capsys.readouterr().err
    assert said.startswith("usage: camelsplat train SCENE [options]\n")
    assert said.endswith(f"camelsplat train: error: {message}\n")


def test_what_fails_later_is_one_line_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    command = ["train", "--synthetic", "--device", "cpu", "--steps", "2", "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="there is no view 99: the scene has 12, numbered from 0"):
        main([*command, "--views", "1,2,99"])
    (tmp_path / "file").write_text("x")
    with pytest.raises(SystemExit, match=r"--out .*file is a file; the results go into a folder"):
        main([*command, "--out", str(tmp_path / "file")])
    monkeypatch.setattr(cli, "save", lambda *_: Gaussians({}))  # an error of ours is a sentence
    with pytest.raises(SystemExit, match="missing attributes"):
        main(command)
    monkeypatch.setattr(cli, "save", lambda *_: int("a bug"))  # and a bug has its traceback
    with pytest.raises(ValueError, match="a bug"):
        main(command)


def test_the_end_names_the_scene_and_how_to_look_at_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["train", "--synthetic", "--device", "cpu", "--steps", "2", "--out", str(tmp_path)])
    out, err = capsys.readouterr()
    assert out.startswith("training on 10 of 12 photos; the other 2 are held back to score the result (--all-photos ")
    assert "the 2 photos held back, compared with renders: PSNR " in out
    assert "{" not in out  # result.json is for programs
    assert out.endswith(f"to look at the scene: camelsplat view {tmp_path / 'gaussians.ply'}\n")
    assert "too few" not in out + err  # nobody asked for the million that the built-in scene cannot reach


EXAMPLE = Path(__file__).parents[1] / "examples" / "custom_loss" / "flatten.py"


@pytest.mark.slow
def test_a_recipe_of_your_own_runs_in_the_command(tmp_path: Path) -> None:
    def flatness(name: str, *flags: str) -> float:
        command = ["train", "--synthetic", "--steps", "60", "--device", "cpu", "--sh-degree", "1"]
        main([*command, "--out", str(tmp_path / name), *flags])
        scales = load(tmp_path / name / "gaussians.ply", device="cpu").get("scales")
        return float((scales.amin(dim=-1) / scales.amax(dim=-1)).mean())

    spec = f"{EXAMPLE}:flat(weight=0.5)"
    assert flatness("flat", "--recipe", spec) < 0.8 * flatness("plain")
    result = json.loads((tmp_path / "flat" / "result.json").read_text())
    assert result["recipe"] == spec
    assert result["settings"] == {"steps": 60, "device": "cpu", "sh_degree": 1}  # what was typed, and nothing else
    assert result["metrics"].keys() == {"psnr", "ssim"}


RECIPES = """
import torch
from camelsplat import from_points
seen = []
def drawn(scene, *, gray=0.5, **settings):
    seen.append(settings)
    g = from_points(scene.points, scene.point_colors, device="cpu")
    return g, lambda view: torch.full((view.height, view.width, 3), gray)
def nothing(scene, **settings):
    return None
def imports(scene, **settings):
    import beside
def fails(scene, **settings):
    from_points(scene.points, scene.point_colors, device="cpu").set("means", 0.0, rows=scene.points)
not_a_function = 3
"""


@pytest.mark.slow
def test_a_recipe_can_say_how_it_is_drawn(tmp_path: Path) -> None:
    (tmp_path / "own_recipes.py").write_text(RECIPES)
    command = ["train", "--synthetic", "--device", "cpu", "--out", str(tmp_path / "out"), "--repeat", "2"]
    main([*command, "--recipe", f"{tmp_path / 'own_recipes.py'}:drawn(gray=0.25)", "--images-on", "host"])
    _, test = synthetic_scene()[0].split()
    expected = evaluate(lambda view: torch.full((view.height, view.width, 3), 0.25), test)
    for seed in (0, 1):
        result = json.loads((tmp_path / "out" / f"seed-{seed}" / "result.json").read_text())
        assert result["settings"] == {"seed": seed, "device": "cpu", "cache_images": False}
        assert result["metrics"] == expected


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("drawn(0.5)", "keyword arguments only"),
        ("not_a_function", "is not a function"),
        ("missing", "is not a function"),
        ("nothing", "a recipe returns the trained Gaussians, or"),
    ],
)
def test_a_bad_recipe_is_one_line(name: str, message: str, tmp_path: Path) -> None:
    (tmp_path / "own_recipes.py").write_text(RECIPES)
    command = ["train", "--synthetic", "--device", "cpu", "--out", str(tmp_path / "out"), "--recipe"]
    with pytest.raises(SystemExit, match=message):
        main([*command, f"{tmp_path / 'own_recipes.py'}:{name}"])
    with pytest.raises(SystemExit, match="no file"):
        main([*command, "nowhere.py:recipe"])
    with pytest.raises(SystemExit, match=r"expected package:name or file.py:name"):
        main([*command, "recipe"])


def test_a_recipe_is_run_as_a_file_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [*sys.path])
    (tmp_path / "own_recipes.py").write_text(RECIPES)
    (tmp_path / "beside.py").write_text("raise ZeroDivisionError")
    command = ["train", "--synthetic", "--device", "cpu", "--out", str(tmp_path / "out"), "--recipe"]
    with pytest.raises(ZeroDivisionError):  # it was found
        main([*command, f"{tmp_path / 'own_recipes.py'}:imports"])
    with pytest.raises(ValueError, match="rows are an index"):  # with the traceback: that is the line to repair
        main([*command, f"{tmp_path / 'own_recipes.py'}:fails"])


@pytest.mark.parametrize("flags", [["--checkpoint-every", "10"], ["--resume"], ["--absgrad"], ["--densify-stop", "9"]])
def test_options_that_a_recipe_does_not_get_are_refused(flags: list[str]) -> None:
    with pytest.raises(SystemExit, match=rf"--recipe: {flags[0]} would do nothing.*name\(weight=0.1\).*run.save"):
        main(["train", "--synthetic", "--device", "cpu", "--recipe", f"{EXAMPLE}:flat", *flags])


def _reached(*_args: object, **_kwargs: object) -> None:
    pytest.fail("this must not be reached")


def test_missing_lpips_stops_a_run_before_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "lpips", None)  # not installed
    monkeypatch.setattr(cli, "Run", _reached)
    with pytest.raises(SystemExit, match=r"--lpips: .*lpips"):
        main(["train", "--synthetic", "--steps", "5", "--device", "cpu", "--out", str(tmp_path), "--lpips"])


def test_no_room_for_lpips_does_not_lose_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def full(*_args: object) -> None:
        raise torch.OutOfMemoryError

    monkeypatch.setattr("camelsplat.eval.protocols.Lpips", lambda *_, **__: full)
    monkeypatch.setattr(cli, "_train_needs", lambda *_: None)
    main(["train", "--synthetic", "--steps", "2", "--device", "cpu", "--lpips", "--out", str(tmp_path)])
    assert json.loads((tmp_path / "result.json").read_text())["metrics"].keys() == {"psnr", "ssim"}
    assert "no LPIPS: the GPU has no room" in caplog.text


@pytest.mark.parametrize("command", ["train", "bench"])
def test_missing_kernels_stop_a_command_before_it_reads_the_scene(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading it can take minutes: a folder of photos goes through COLMAP first."""

    def unavailable(library: str, _device: str) -> None:
        raise _kernels.KernelUnavailableError(library, "no binary for sm_75")

    monkeypatch.setattr(_kernels, "load_module", unavailable)
    monkeypatch.setattr(cli, "_scene", _reached)
    with pytest.raises(SystemExit, match=r"no binary for sm_75\n.*camelsplat check.*--backend reference"):
        main([command, "photos", "--device", "cuda", "--out", str(tmp_path / "out")])


def test_mcmc_stops_where_it_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    monkeypatch.setattr(cli, "_train", seen.append)
    main(["train", "--synthetic", "--device", "cpu", "--strategy", "mcmc", "--densify-stop", "700"])
    strategy = cli._strategy(seen[0])
    assert isinstance(strategy, MCMCStrategy)
    assert strategy.stop == 700


@pytest.mark.parametrize(
    ("strategy", "flags"),
    [
        ("mcmc", ["--absgrad"]),
        ("mcmc", ["--reset-every", "0"]),
        ("mcmc", ["--reset-opacity", "0.1"]),
        ("mcmc", ["--grad-threshold", "0.0004"]),
        ("budget", ["--grad-threshold", "0"]),
        ("budget", ["--reset-opacity", "0.1"]),
        ("classic", ["--budget", "700"]),
    ],
)
def test_options_that_a_strategy_does_not_read_are_refused(strategy: str, flags: list[str]) -> None:
    with pytest.raises(SystemExit, match=f"{flags[0]} has no effect with --strategy {strategy}"):
        main(["train", "--synthetic", "--device", "cpu", "--strategy", strategy, *flags])


def test_an_end_for_a_schedule_that_is_not_there_is_refused() -> None:
    with pytest.raises(SystemExit, match="--resolution-until has no effect without --resolution-schedule"):
        main(["train", "--synthetic", "--device", "cpu", "--resolution-until", "20"])


@pytest.mark.parametrize("flags", [[], ["--resume"], ["--skip-done"]])
def test_the_result_of_another_scene_stays(flags: list[str], tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out/result.json").write_text('{"scene": "garden"}')
    with pytest.raises(SystemExit, match=r"there is no folder .*stump"):  # mistyped: said first
        main(["train", str(tmp_path / "stump"), "--device", "cpu", "--out", str(tmp_path / "out"), *flags])
    (tmp_path / "stump").mkdir()
    with pytest.raises(SystemExit, match=r"holds the result of garden: give stump a folder of its own with --out"):
        main(["train", str(tmp_path / "stump"), "--device", "cpu", "--out", str(tmp_path / "out"), *flags])


@pytest.mark.parametrize("flags", [[], ["--resume"]])
def test_the_checkpoint_of_another_scene_stays(
    flags: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(cli, "save", _stop)
        with pytest.raises(SystemExit, match="130"):
            main([*FLAGS, "--out", str(tmp_path / "out")])
    (tmp_path / "stump").mkdir()
    with pytest.raises(
        SystemExit, match=r"holds a stopped run of synthetic: give stump a folder of its own with --out"
    ):
        main(["train", str(tmp_path / "stump"), "--device", "cpu", "--out", str(tmp_path / "out"), *flags])


@pytest.mark.parametrize("flags", [[], ["--resume"], ["--skip-done"]])
def test_the_built_in_scene_gives_way(flags: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "result.json").write_text('{"scene": "synthetic"}')
    trained = []
    monkeypatch.setattr(cli, "_train", lambda args: trained.append(args.scene))
    main(["train", "garden", "--device", "cpu", "--out", str(tmp_path), *flags])
    assert trained == ["garden"]


def test_a_scene_in_the_folder_one_is_in_has_a_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "garden").mkdir()
    monkeypatch.chdir(tmp_path / "garden")
    assert cli._name(argparse.Namespace(synthetic=False, scene=".")) == "garden"


def test_the_lines_say_how_long_it_takes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["train", "--synthetic", "--device", "cpu", "--steps", "6", "--log-every", "3", "--out", str(tmp_path)])
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("step ")]
    assert re.fullmatch(r"step 3 of 6  loss 0\.\d+  \d+ Gaussians  about \d+ s left", lines[0])
    assert re.fullmatch(r"step 6 of 6  loss 0\.\d+  \d+ Gaussians", lines[1])
    assert [cli._duration(s) for s in (40, 150, 7300)] == ["40 s", "2 min", "2.0 h"]


def test_refined_cameras_are_written_and_read_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    turned = torch.linalg.qr(torch.eye(4) + 0.01).Q
    monkeypatch.setattr(PoseRefinement, "viewmats", lambda _, viewmats: turned @ viewmats)
    command = ["train", "--synthetic", "--steps", "2", "--device", "cpu", "--out", str(tmp_path)]
    main([*command, "--pose-opt"])
    scene = synthetic_scene()[0]
    train, test = scene.with_cameras(tmp_path / "cameras.json").split()
    assert torch.equal(train.viewmats, turned @ scene.split()[0].viewmats)
    assert torch.equal(test.viewmats, scene.split()[1].viewmats)  # held-out photos keep theirs
    with monkeypatch.context() as patch:
        patch.setattr(cli, "_steps", _stop)
        with pytest.raises(SystemExit, match="130"):
            main(command)
    assert (tmp_path / "cameras.json").exists()  # they belong to the result that is still there
    main(command)
    as_given = scene.with_cameras(tmp_path / "cameras.json")
    assert torch.equal(as_given.viewmats, scene.viewmats)  # not those of the run before


@pytest.mark.parametrize(
    ("flags", "said"),
    [
        (["--images", "images_4"], ""),
        ([], "are at --images images_4; these"),
        (["--images", "images_4", "--downscale", "2"], "are without --downscale; these"),
        (["--downscale", "2"], "are at --images images_4 and without --downscale; these"),
    ],
)
def test_a_benchmark_scene_at_another_size_is_named(
    flags: list[str], said: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_scene", _stop)
    with pytest.raises(SystemExit, match="130"):
        main(["train", "data/garden", "--device", "cpu", *flags])
    out = capsys.readouterr().out
    assert f"published scores of garden {said}" in out if said else "published" not in out

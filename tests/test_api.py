"""What the Python interface promises: one recipe, no silent slow run, start values that a strategy brings."""

import json
import logging
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

import camelsplat as cs
from camelsplat import _kernels, cli
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.io.ply import save_ply

render_module = sys.modules["camelsplat.render"]  # `camelsplat.render` is the function


@pytest.fixture(autouse=True)
def _log_anew() -> Iterator[None]:
    render_module._say.cache_clear()
    yield
    render_module._say.cache_clear()


def _gpu(monkeypatch: pytest.MonkeyPatch, *, kernels: bool) -> None:
    """A machine with a GPU, with or without kernels that load."""

    def load(library: str, device: torch.device) -> None:
        if not kernels:
            raise _kernels.KernelUnavailableError(library, f"none for {device}")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(render_module, "load_module", load)


def test_the_device_is_the_gpu_if_there_is_one(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for _ in range(3):
        assert render_module.resolve_device() == torch.device("cpu")
    assert [r.levelno for r in caplog.records] == [logging.WARNING]  # once, and with the reason
    assert _kernels.no_cuda_reason() in caplog.text
    _gpu(monkeypatch, kernels=True)
    assert render_module.resolve_device().type == "cuda"
    assert render_module.resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert render_module.resolve_device("cuda:0") == torch.device("cuda:0")
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES=1"):
        render_module.resolve_device(torch.device("cuda", 1))
    with pytest.raises(SystemExit, match="CUDA_VISIBLE_DEVICES=1"):
        cli.main(["train", "--synthetic", "--device", "cuda:1"])


def test_a_gpu_without_kernels_is_an_error_not_a_slow_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, "camelsplat")
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    _gpu(monkeypatch, kernels=True)
    assert render_module.resolve_backend("auto", cuda) == "cuda"
    for _ in range(3):
        assert render_module.resolve_backend("auto", cuda, fused=True) == "fused"
    assert render_module.resolve_backend("auto", cpu) == "reference"
    assert caplog.messages == ["cuda tier on cuda", "fused tier on cuda", "reference tier on cpu"]
    with pytest.raises(ValueError, match="unknown backend"):
        render_module.resolve_backend("fast", cpu)
    _gpu(monkeypatch, kernels=False)
    for backend in ("auto", "cuda", "fused"):
        with pytest.raises(_kernels.KernelUnavailableError):
            render_module.resolve_backend(backend, cuda)
    assert render_module.resolve_backend("reference", cuda) == "reference"  # asked for by name


def test_the_command_does_not_start_a_real_scene_on_the_cpu(tmp_path: Path) -> None:
    flags = ["train", str(tmp_path), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match=re.escape(_kernels.no_cuda_reason()) + ".*--device cpu"):
        cli.main(flags)
    with pytest.raises(SystemExit, match="is empty"):  # it goes on when asked to
        cli.main([*flags, "--device", "cpu"])


@pytest.mark.parametrize("strategy", ["budget", "classic", "mcmc"])
def test_train_in_python_is_the_command(tmp_path: Path, strategy: str) -> None:
    size = None if strategy == "classic" else 90
    flags = ["--steps", "12", "--seed", "3", "--strategy", strategy, "--log-every", "1000"]
    flags += [] if size is None else ["--budget", str(size)]
    cli.main(["train", "--synthetic", *flags, "--out", str(tmp_path)])
    train, test = synthetic_scene()[0].split()
    assert (len(train), len(test)) == (10, 2)
    gaussians = cs.fit(train, steps=12, strategy=strategy, budget=size, seed=3, progress=False)
    save_ply(gaussians, tmp_path / "python.ply")
    assert (tmp_path / "python.ply").read_bytes() == (tmp_path / "gaussians.ply").read_bytes()
    assert json.loads((tmp_path / "result.json").read_text())["absgrad"] == (strategy == "budget")


def test_a_budget_below_the_initial_points_thins_them() -> None:
    scene, _ = synthetic_scene(size=16)
    scene.points = torch.arange(300.0).reshape(100, 3)
    scene.point_colors = scene.points / 300
    assert len(cs.Run(scene, budget=200, steps=1).gaussians) == 100
    thin = cs.Run(scene, budget=40, steps=1).gaussians
    points = thin.params["means"].detach()
    assert len(points.unique(dim=0)) == len(thin) == 40
    assert torch.allclose(thin.params["sh0"][:, 0] * 0.28209479177387814 + 0.5, points / 300, atol=1e-6)
    assert len(scene.points) == 100  # the caller's scene stays as it was


@pytest.mark.parametrize(
    ("config", "opacity", "scale"),
    [({}, 0.5, 0.1), ({"init_opacity": 0.3}, 0.3, 0.1), ({"init_scale": 1.0}, 0.5, 1.0)],
)
def test_mcmc_brings_its_start_values_and_the_user_wins(config: dict[str, Any], opacity: float, scale: float) -> None:
    scene, _ = synthetic_scene(size=16)
    plain = cs.Run(scene, strategy="classic").gaussians
    assert float(plain.get("opacities")[0]) == pytest.approx(0.1)
    mcmc = cs.Run(scene, strategy=cs.strategies.mcmc(200), **config).gaussians
    assert float(mcmc.get("opacities")[0]) == pytest.approx(opacity)
    assert float((mcmc.get("scales") / plain.get("scales"))[0, 0]) == pytest.approx(scale)


@pytest.mark.parametrize(
    ("settings", "what"),
    [
        ({"pose_opt": True}, "learned cameras"),
        ({"mip": True}, "Mip-Splatting filters"),
        ({"sh_degree": 0}, "one colour"),
        ({"sh_degree": 4}, "SH degree 4"),
    ],
)
def test_what_the_fused_tier_cannot_do_takes_the_cuda_tier(settings: dict[str, Any], what: str) -> None:
    scene, _ = synthetic_scene(size=16)
    assert what in str(cs.Run(scene, steps=1, **settings)._beyond_fused())
    with pytest.raises(NotImplementedError, match=what):
        cs.Run(scene, steps=1, backend="fused", **settings)
    assert cs.Run(scene, steps=1, dropout=0.1, appearance="affine")._beyond_fused() is None


def test_depth_comes_when_asked_for() -> None:
    scene, truth = synthetic_scene(size=16)
    assert cs.render(truth, scene[0]).depth is None
    depth = cs.render(truth, scene[0], depth=True).depth
    assert depth is not None
    assert depth.shape == (16, 16)


def test_a_checkpoint_of_another_format_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scene, _ = synthetic_scene(size=16)
    run = cs.Run(scene, steps=2, device=torch.device("cpu"))
    run.save(tmp_path / "now.pt")
    run.load(tmp_path / "now.pt")
    monkeypatch.setattr(sys.modules["camelsplat.train.run"], "CHECKPOINT_FORMAT", 99)
    with pytest.raises(ValueError, match=r"format \d, this version reads 99"):
        run.load(tmp_path / "now.pt")


def test_the_help_shows_the_few_options_first(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["train", "--help"])
    first, _, more = capsys.readouterr().out.partition("more options:")
    shown = re.findall(r"^  (--[a-z-]+)", first, re.MULTILINE)
    assert len(shown) <= 10
    assert {"--out", "--steps", "--images", "--strategy", "--budget", "--device"} <= set(shown)
    assert "--backend" in more

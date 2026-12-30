"""Metrics, protocols and the training loop on the synthetic scene."""

import json
import subprocess
from pathlib import Path

import pytest
import torch

from camelsplat import Run, View, __version__, cli, from_points, image_loss, render, strategies
from camelsplat.cli import main
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.eval.metrics import psnr, ssim
from camelsplat.eval.protocols import (
    PROTOCOLS,
    evaluate,
    get_protocol,
    mipnerf360_image_folder,
)


def _run(steps: int = 60, seed: int = 0) -> Run:
    scene, _ = synthetic_scene(n_gaussians=60, n_views=8, size=32)
    strategy = strategies.classic(start=19, every=20, stop=1000, reset_every=50)
    return Run(scene, strategy=strategy, steps=steps, sh_degree=1, sh_degree_interval=20, seed=seed)


def test_metrics() -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.rand(24, 24, 3, generator=g, dtype=torch.float64)
    b = (a + 0.1 * torch.rand(24, 24, 3, generator=g, dtype=torch.float64)).clamp(0, 1)
    assert psnr(a, a + 0.1) == pytest.approx(20.0)
    assert ssim(a, a) == pytest.approx(1.0)
    assert 0 < ssim(a, b) < 1
    assert ssim(a, b) == pytest.approx(float(ssim(b, a)))


def test_protocol_registry() -> None:
    assert "mipnerf360" in PROTOCOLS
    assert {p.name for p in PROTOCOLS.values() if p.validated} == {"mipnerf360", "tnt-nvs", "deepblending"}
    assert mipnerf360_image_folder("garden") == "images_4"
    assert mipnerf360_image_folder("kitchen") == "images_2"
    scene, truth = synthetic_scene(n_gaussians=30, n_views=9, size=24)
    protocol = get_protocol("mipnerf360")
    assert protocol.split is not None
    train, test = protocol.split(scene)
    assert test == [0, 8]
    assert len(train) == 7
    metrics = evaluate(truth, scene.subset(test))
    assert metrics["psnr"] > 45  # only the 8-bit quantisation separates render and target
    assert metrics["ssim"] > 0.99
    with pytest.raises(KeyError, match="unknown protocol"):
        get_protocol("nope")


def test_evaluate_what_is_drawn() -> None:
    scene, g = synthetic_scene(n_gaussians=30, n_views=9, size=24)
    test = scene.split()[1]
    assert evaluate(lambda view: render(g, view).image, test) == evaluate(g, test)
    white = evaluate(g, test, background=(1, 1, 1))
    assert white["psnr"] < evaluate(g, test)["psnr"]
    g.buffers["filter3d"] = torch.full((30,), 1e-3)  # training with `mip` leaves it: then every render is antialiased
    assert evaluate(g, test) == evaluate(g, test, antialiased=True) != evaluate(g, test, antialiased=False)
    with pytest.raises(TypeError, match="draws as it likes"):
        evaluate(lambda view: render(g, view).image, test, background=(1, 1, 1))
    with pytest.raises(ValueError, match="no held-out photos"):
        evaluate(g, scene.subset([]))


def _mean_psnr(run: Run) -> float:
    scene = run.scene
    with torch.no_grad():
        values = [psnr(render(run.gaussians, scene.view(i)).image, scene.image(i)) for i in range(len(scene))]
    return float(torch.stack(values).mean())


@pytest.mark.slow
def test_training_improves_and_densifies() -> None:
    # A quarter of the points: the fit needs the Gaussians that densification adds.
    scene, _ = synthetic_scene(n_gaussians=60, n_views=8, size=32)
    assert scene.points is not None
    assert scene.point_colors is not None
    init = from_points(scene.points[::4], scene.point_colors[::4], sh_degree=1)
    strategy = strategies.classic(start=49, every=50, stop=160, grad_threshold=3e-3)
    run = Run(scene, gaussians=init, strategy=strategy, steps=300, sh_degree=1, sh_degree_interval=50)
    n_start, before = len(run.gaussians), _mean_psnr(run)
    run.train(until=159)
    assert all(len(v) == len(run.gaussians) for v in run.gaussians.buffers.values())
    run.train()
    assert _mean_psnr(run) > before + 2  # 164 seeds: 3.9 on average, 2.1 at least
    assert len(run.gaussians) > 3 * n_start
    assert not run.gaussians.buffers  # the statistics are gone with the last refinement


@pytest.mark.slow
def test_same_seed_same_result_and_checkpoint_resume(tmp_path: Path) -> None:
    full = _run(steps=50)
    full.train()
    again = _run(steps=50)
    again.train(until=30)
    again.save(tmp_path / "ckpt.pt")
    resumed = _run(steps=50)
    resumed.load(tmp_path / "ckpt.pt")
    again.train()
    resumed.train()
    for name, value in full.gaussians.params.items():
        assert torch.equal(again.gaussians.params[name], value), name
        assert torch.equal(resumed.gaussians.params[name], value), name
    other = _run(steps=50, seed=1)
    other.train()
    assert len(other.gaussians) != len(full.gaussians) or not torch.equal(
        other.gaussians.params["means"], full.gaussians.params["means"]
    )


def test_a_loss_can_name_its_terms() -> None:
    def loss(run: Run, view: View) -> dict[str, torch.Tensor]:
        image = image_loss(run.render(view).image, view.image)
        return {"image": image, "opacity": 0.01 * run.gaussians.get("opacities").mean()}

    run = _run()
    run.train(loss, until=1)
    assert set(run.losses) == {"image", "opacity"}
    assert float(run.losses["opacity"]) == pytest.approx(0.001)
    assert not run.losses["image"].requires_grad


@pytest.mark.slow
def test_cli_trains_the_synthetic_scene(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["train", "--synthetic", "--steps", "10", "--device", "cpu", "--out", str(tmp_path)])
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["protocol"] == "mipnerf360"
    assert result["steps"] == 10
    assert set(result["metrics"]) == {"psnr", "ssim"}
    assert (tmp_path / "gaussians.ply").exists()
    main(["protocols"])
    assert "mipnerf360" in capsys.readouterr().out


def test_cli_bench(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "bench" / "result.json"
    main(
        ["bench", "--synthetic", "--device", "cpu", "--warmup", "2", "--steps", "3", "--frames", "4", "--out", str(out)]
    )
    result = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == result
    assert result["version"] == __version__
    assert result["backend"] == "reference"  # auto: the kernels need a CUDA device
    assert result["train_steps_per_second"] > 0
    assert result["render_frames_per_second"] > 0
    assert result["frames"] == 4
    assert result["peak_memory_gb"] is None


def test_the_commit_is_that_of_camelsplat_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Installed inside of somebody's project, camelSplat must not take the commit of that project for its own."""
    git = ["git", "-C", str(tmp_path), "-c", "user.name=a", "-c", "user.email=a", "-c", "commit.gpgsign=false"]
    for command in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "theirs"]):
        subprocess.run([*git, *command], check=True)  # noqa: S603
    for folder, found in (("src", True), ("libs", False), (".venv/lib/python3.12/site-packages", False)):
        monkeypatch.setattr(cli, "__file__", str(tmp_path / folder / "camelsplat" / "cli.py"))
        (tmp_path / folder).mkdir(parents=True)
        assert (cli._commit() is not None) == found, folder

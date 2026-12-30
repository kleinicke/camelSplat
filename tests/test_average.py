"""The mean over the last part of a run: what it is, that training does not notice it, and when it starts again."""

from pathlib import Path

import pytest
import torch

from camelsplat import Gaussians, Run
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.train import average
from camelsplat.train.run import Rule


def trained(
    share: float, *, seen: list[Gaussians] | None = None, rule: Rule | None = None, backend: str = "auto"
) -> Gaussians:
    """40 steps; `seen` gets the set after every step."""
    scene, _ = synthetic_scene(n_gaussians=200, n_views=4, size=24)
    device = "cuda" if backend == "fused" else "cpu"
    run = Run(scene, strategy=rule, steps=40, average=share, backend=backend, device=device, deterministic=True)
    run.train(progress=lambda run: None if seen is None else seen.append(run.gaussians.copy()))
    return run.gaussians


@pytest.mark.parametrize("backend", ["reference", pytest.param("fused", marks=pytest.mark.gpu)])
def test_the_result_is_the_mean_of_every_tenth_set(backend: str) -> None:
    if backend == "fused" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    alone: list[Gaussians] = []
    trained(0, seen=alone, backend=backend)
    averaged: list[Gaussians] = []
    trained(0.5, seen=averaged, backend=backend)
    for name, value in averaged[-1].params.items():
        assert torch.equal(averaged[-2].params[name], alone[-2].params[name])  # training has not noticed
        mean = (alone[29].params[name] + alone[39].params[name]) / 2  # after 30 and 40 steps; the half begins behind 20
        torch.testing.assert_close(value, mean)
    assert not torch.equal(averaged[-1].params["means"], alone[-1].params["means"])


def test_a_short_run_is_not_averaged() -> None:
    for name, value in trained(0).params.items():
        assert torch.equal(trained(0.05).params[name], value)  # two steps: only the last is one of the tenth


@pytest.mark.gpu
def test_the_mean_moves_to_main_memory_when_the_gpu_is_full(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    usual = trained(0.5, backend="fused")
    monkeypatch.setattr(average, "SAFE", 0.0)
    for name, value in trained(0.5, backend="fused").params.items():
        torch.testing.assert_close(value, usual.params[name])


@pytest.mark.parametrize("change", ["rows", "values"])
def test_the_mean_starts_again_when_the_set_changes(change: str) -> None:
    def rule(run: Run) -> None:
        if run.step == 35 and change == "rows":
            run.gaussians.prune(torch.arange(5))
        elif run.step == 35:
            run.gaussians.set("opacities", 0.5)

    for name, value in trained(0, rule=rule).params.items():
        assert torch.equal(trained(0.5, rule=rule).params[name], value)  # only the last set is left


def test_a_checkpoint_has_the_mean_so_far(tmp_path: Path) -> None:
    scene, _ = synthetic_scene(n_gaussians=200, n_views=4, size=24)
    runs = [Run(scene, strategy=None, steps=40, average=0.5, device="cpu") for _ in range(2)]
    runs[0].train(until=33)
    runs[0].save(tmp_path / "run.pt")
    runs[1].load(tmp_path / "run.pt")
    for run in runs:
        run.train()
    for name, value in runs[0].gaussians.params.items():
        assert torch.equal(runs[1].gaussians.params[name], value)


@pytest.mark.parametrize("share", [-0.1, True, 1.5])
def test_the_share_is_checked(share: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        Run(synthetic_scene(size=16)[0], average=share)

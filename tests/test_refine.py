"""Pose refinement and appearance correction recover a known perturbation of the cameras and the images."""

from typing import Any

import pytest
import torch

from camelsplat import (
    Run,
    render,
)
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.train.refine import AppearanceCorrection, BilateralGrid, PoseRefinement, se3_exp


def test_se3_exp_matches_matrix_exp() -> None:
    xi = torch.tensor([[0.1, -0.2, 0.3, 0.4, -0.5, 0.2], [0.0, 0.0, 0.0, 1e-5, 0.0, -2e-5]], dtype=torch.float64)
    twist = torch.zeros(2, 4, 4, dtype=torch.float64)
    twist[:, :3, 3] = xi[:, :3]
    o = xi[:, 3:]
    twist[:, 0, 1], twist[:, 0, 2], twist[:, 1, 2] = -o[:, 2], o[:, 1], -o[:, 0]
    twist[:, 1, 0], twist[:, 2, 0], twist[:, 2, 1] = o[:, 2], -o[:, 1], o[:, 0]
    assert torch.allclose(se3_exp(xi), torch.linalg.matrix_exp(twist), atol=1e-12)
    zero = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    assert torch.equal(se3_exp(zero).detach(), torch.eye(4, dtype=torch.float64))
    (se3_exp(zero)[:3, :].sum()).backward()
    assert zero.grad is not None
    assert torch.isfinite(zero.grad).all()


def _frozen_run(scene, truth, steps: int = 300, **options: Any) -> Run:
    """The true Gaussians held still, so only the correction can explain the views."""
    run = Run(
        scene, gaussians=truth, strategy=None, steps=steps, sh_degree=0, ssim_weight=0.0, cache_images=False, **options
    )
    for group in run.optimizer.param_groups:
        group["lr"] = 0.0
    run._means_lr = 0.0
    return run


@pytest.mark.slow
def test_pose_refinement_recovers_perturbed_cameras() -> None:
    scene, truth = synthetic_scene(n_gaussians=120, n_views=6, size=48)
    true = scene.viewmats.clone()
    g = torch.Generator().manual_seed(0)
    noise = torch.cat([0.02 * torch.randn(6, 3, generator=g), 0.01 * torch.randn(6, 3, generator=g)], dim=1)
    scene.viewmats = se3_exp(noise) @ true
    run = _frozen_run(scene, truth, steps=600, pose_opt=PoseRefinement(lr=5e-3, start=0, weight=0.0))
    run.train()
    before = (scene.viewmats - true).abs().amax()
    after = (run.scene.viewmats - true).abs().amax()
    assert after < 0.1 * before


@pytest.mark.slow
def test_appearance_correction_learns_the_gain(tmp_path) -> None:
    scene, truth = synthetic_scene(n_gaussians=120, n_views=4, size=48)
    gain = torch.tensor([0.7, 0.9, 1.0])
    scene.images = [img.float() / (255.0 if img.dtype == torch.uint8 else 1.0) for img in scene.images]
    scene.images[2] = scene.images[2] * gain
    option = AppearanceCorrection(lr=5e-3, start=0, weight=0.0)
    run = _frozen_run(scene, truth, appearance=option)
    learned = run._appearance
    run.train()
    with torch.no_grad():
        image = render(truth, scene.view(2)).image
        a, b = learned.transform(2)
        before = (image - scene.images[2]).abs().mean()
        after = (image @ a.T + b - scene.images[2]).abs().mean()
    assert after < 0.25 * before  # the colours are correlated, so `A` itself is not unique
    a0, _ = learned.transform(0)
    assert torch.allclose(a0, torch.eye(3), atol=0.05)
    run.save(tmp_path / "ckpt.pt")
    restored = _frozen_run(scene, truth, appearance=option)
    restored.load(tmp_path / "ckpt.pt")
    assert torch.equal(restored._appearance.params.detach(), learned.params.detach())


@pytest.mark.slow
def test_bilateral_grid_starts_at_identity_and_learns_vignetting() -> None:
    scene, truth = synthetic_scene(n_gaussians=120, n_views=4, size=48)
    scene.images = [img.float() / (255.0 if img.dtype == torch.uint8 else 1.0) for img in scene.images]
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij")
    vignette = (1 - 0.3 * (xs**2 + ys**2) / 2)[..., None]
    scene.images[1] = scene.images[1] * vignette
    run = _frozen_run(scene, truth, steps=400, appearance=BilateralGrid(size=(4, 4, 2), lr=1e-2, tv_weight=0.0))
    learned = run._appearance
    image = scene.images[0]
    assert torch.allclose(learned._apply(0, image), image, atol=1e-6)
    run.train()
    with torch.no_grad():
        render_1 = render(truth, scene.view(1)).image
        before = (render_1 - scene.images[1]).abs().mean()
        after = (learned._apply(1, render_1) - scene.images[1]).abs().mean()
    assert after < 0.4 * before

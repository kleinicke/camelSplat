"""A small synthetic scene: random Gaussians seen from a ring of cameras.

Rendered with the reference tier, so it needs no data and no GPU. Used by the tests and by `camelsplat train
--synthetic` to check an installation end to end.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from camelsplat.data.scene import Scene
from camelsplat.data.view import View, look_at
from camelsplat.render import render
from camelsplat.scene.gaussians import Gaussians


def synthetic_scene(
    *,
    n_gaussians: int = 150,
    n_views: int = 12,
    size: int = 48,
    sh_degree: int = 0,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> tuple[Scene, Gaussians]:
    """A scene and the Gaussians it was rendered from.

    The scene's point cloud is a jittered copy of the true centres with their base colours, so training from it
    is a well-posed small problem.

    Args:
        n_gaussians: Number of ground-truth Gaussians, inside a unit cube around the origin.
        n_views: Cameras on a ring around it.
        size: Image width and height.
        sh_degree: SH degree of the ground truth.
        seed: Seed of everything random here.
        dtype: Floating-point type of the scene.
    """
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape: int) -> Tensor:
        return torch.rand(shape, generator=rng, dtype=dtype)

    truth = Gaussians(
        {
            "means": rand(n_gaussians, 3) - 0.5,
            "scales": torch.log(0.03 + 0.09 * rand(n_gaussians, 3)),
            "quats": torch.nn.functional.normalize(rand(n_gaussians, 4) - 0.5, dim=-1),
            "opacities": torch.logit(0.3 + 0.65 * rand(n_gaussians)),
            "sh0": (rand(n_gaussians, 1, 3) - 0.5) / 0.28209479177387814,
            "shN": 0.2 * (rand(n_gaussians, (sh_degree + 1) ** 2 - 1, 3) - 0.5),
        }
    )
    viewmats = []
    for i in range(n_views):
        angle = 2 * math.pi * i / n_views
        eye = torch.tensor([2.5 * math.cos(angle), 2.5 * math.sin(angle), 0.8 * math.sin(3 * angle)], dtype=dtype)
        viewmats.append(look_at(eye, torch.zeros(3, dtype=dtype), torch.tensor([0.0, 0.0, 1.0], dtype=dtype)))
    K = torch.tensor([[1.5 * size, 0, size / 2], [0, 1.5 * size, size / 2], [0, 0, 1]], dtype=dtype)
    with torch.no_grad():
        images = [
            render(
                truth,
                View(
                    v,
                    K,
                    size,
                    size,
                ),
                background=torch.zeros(3, dtype=dtype),
            ).image
            for v in viewmats
        ]
    scene = Scene(
        names=[f"{i:03d}.png" for i in range(n_views)],
        viewmats=torch.stack(viewmats),
        Ks=K.expand(n_views, 3, 3).clone(),
        sizes=[(size, size)] * n_views,
        images=images,
        points=truth.params["means"].detach() + 0.02 * (rand(n_gaussians, 3) - 0.5),
        point_colors=(truth.params["sh0"].detach()[:, 0] * 0.28209479177387814 + 0.5).clamp(0, 1),
    )
    return scene, truth

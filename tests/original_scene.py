"""A small scene and the arguments of an original-style rasteriser call for it."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from camelsplat.compat.original import GaussianRasterizationSettings
from camelsplat.scene.gaussians import SCHEMA_3DGS, Gaussians

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.scene.gaussians import Attribute

W, H = 32, 24
NEAR = 0.01
BACKGROUND = torch.tensor([0.1, 0.5, 0.9])


def gaussians(
    n: int = 40, *, schema: tuple[Attribute, ...] = SCHEMA_3DGS, n_scales: int = 3, device: str = "cpu"
) -> Gaussians:
    g = torch.Generator().manual_seed(0)
    raw = {
        "means": torch.cat([1.4 * (torch.rand(n, 2, generator=g) - 0.5), 2 + torch.rand(n, 1, generator=g)], 1),
        "scales": (0.05 + 0.15 * torch.rand(n, n_scales, generator=g)).log(),
        "quats": torch.nn.functional.normalize(torch.rand(n, 4, generator=g) - 0.5, dim=-1),
        "opacities": 2 * torch.rand(n, generator=g),
        "sh0": torch.rand(n, 1, 3, generator=g) - 0.5,
        "shN": 0.5 * (torch.rand(n, 3, 3, generator=g) - 0.5),
    }
    return Gaussians({k: v.to(device) for k, v in raw.items()}, schema)


def camera(cx: float = W / 2, device: str = "cpu") -> tuple[Tensor, Tensor]:
    angle = 0.2
    viewmat = torch.tensor(
        [
            [math.cos(angle), 0.0, math.sin(angle), -0.4],
            [0.0, 1.0, 0.0, 0.1],
            [-math.sin(angle), 0.0, math.cos(angle), 0.2],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    K = torch.tensor([[40.0, 0.0, cx], [0.0, 48.0, H / 2], [0.0, 0.0, 1.0]])
    return viewmat.to(device), K.to(device)


def settings(viewmat: Tensor, K: Tensor, **changes: Any) -> GaussianRasterizationSettings:
    far = 100.0
    P = torch.zeros(4, 4).to(viewmat)
    P[0, 0], P[1, 1] = 2 * K[0, 0] / W, 2 * K[1, 1] / H
    P[0, 2], P[1, 2] = 2 * K[0, 2] / W - 1, 2 * K[1, 2] / H - 1
    P[2, 2], P[2, 3], P[3, 2] = far / (far - NEAR), -far * NEAR / (far - NEAR), 1.0
    values: dict[str, Any] = {
        "image_height": H,
        "image_width": W,
        "tanfovx": W / (2 * float(K[0, 0])),
        "tanfovy": H / (2 * float(K[1, 1])),
        "bg": BACKGROUND.to(viewmat),
        "scale_modifier": 1.0,
        "viewmatrix": viewmat.T,
        "projmatrix": viewmat.detach().T @ P.T,
        "sh_degree": 1,
        "campos": viewmat.detach().inverse()[:3, 3],
        "prefiltered": False,
        "debug": False,
    }
    return GaussianRasterizationSettings(**values | changes)


def primitives(g: Gaussians) -> dict[str, Any]:
    return {
        "means3D": g.params["means"],
        "means2D": torch.zeros_like(g.params["means"], requires_grad=True),
        "shs": torch.cat([g.params["sh0"], g.params["shN"]], dim=1),
        "opacities": g.get("opacities")[:, None],
        "scales": g.get("scales"),
        "rotations": g.params["quats"],
    }


def train(g: Gaussians) -> list[Tensor]:
    return [p.requires_grad_() for p in g.params.values()]


def grads(params: list[Tensor]) -> list[Tensor]:
    out = [p.grad for p in params if p.grad is not None]
    assert len(out) == len(params)
    for p in params:
        p.grad = None
    return out

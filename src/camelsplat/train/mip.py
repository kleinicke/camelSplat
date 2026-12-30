"""The 3D smoothing filter of Mip-Splatting.

Written from Yu et al. 2024 ("Mip-Splatting: Alias-free 3D Gaussian Splatting"), section 5.1. A Gaussian cannot
carry detail finer than the training images sampled it: with focal length `f` and depth `d`, one pixel covers
`d / f` in the scene, so the highest sampling rate over the cameras that see a Gaussian is `nu = max(f / d)`.
Each Gaussian is rendered convolved with an isotropic Gaussian of variance `s / nu^2`, which keeps it from
shrinking below what was observed, and so from turning into a thin spike when the camera zooms in.

From the paper: `nu` (eq. 7 and 8) with a Gaussian counted as seen when its centre is inside a camera's view frustum,
whatever is in front of it; the filter (eq. 9); `s = 0.2` and a new `nu` every 100 steps (section 6.1). The paper leaves
open, and we chose: the frustum starts at the near plane of our renderer and ends at the edge of the image; of the two
focal lengths of a camera the larger one counts; a Gaussian that no camera sees gets the rate of the camera that would
sample it most finely if it were turned towards it, `max(f / distance)`; `nu` is also new whenever the set of
Gaussians changed.

The filter is a per-Gaussian buffer `filter3d` that `camelsplat.render.render` applies; the 2D half of the method
is the `antialiased` of a render. A file holds plain Gaussians, with the filter written into them (`bake`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from camelsplat.render import filtered

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.scene.gaussians import Gaussians
    from camelsplat.train.run import Run

NEAR = 0.01  # the near plane of `camelsplat.render.render`


@torch.no_grad()
def sampling_rate(
    means: Tensor, viewmats: Tensor, Ks: Tensor, sizes: list[tuple[int, int]], *, chunk: int = 1 << 22
) -> Tensor:
    """Highest sampling rate `f / d` of every point over the cameras that see it `[N]`; `0` for unseen points.

    Args:
        means: Points `[N, 3]`.
        viewmats: World-to-camera transforms `[V, 4, 4]`.
        Ks: Intrinsics `[V, 3, 3]`.
        sizes: `(width, height)` per camera.
        chunk: Upper bound for `points x cameras` evaluated at once.
    """
    rate = means.new_zeros(len(means))
    step = max(1, chunk // max(len(means), 1))
    wh = torch.tensor(sizes, dtype=means.dtype, device=means.device)
    for first in range(0, len(viewmats), step):
        R, t = viewmats[first : first + step, :3, :3], viewmats[first : first + step, :3, 3]
        K, size = Ks[first : first + step, None], wh[first : first + step, None]
        cam = torch.einsum("vij,nj->vni", R, means) + t[:, None]
        depth = cam[..., 2].clamp_min(NEAR)
        focal = K[..., [0, 1], [0, 1]]
        pixel = focal * cam[..., :2] / depth[..., None] + K[..., :2, 2]
        seen = (cam[..., 2] > NEAR) & ((pixel >= 0) & (pixel <= size)).all(dim=-1)
        rate = torch.maximum(rate, torch.where(seen, focal.amax(dim=-1) / depth, 0.0).amax(dim=0))
    return rate


@torch.no_grad()
def bake(gaussians: Gaussians) -> None:
    """Write the filtered scales and opacities into the parameters and drop the filter (for export)."""
    if "filter3d" not in gaussians.buffers:
        return
    scales, opacities = filtered(gaussians.get("scales"), gaussians.get("opacities"), gaussians.buffers["filter3d"])
    gaussians.assign("scales", scales.log())
    gaussians.assign("opacities", torch.logit(opacities.clamp(1e-6, 1 - 1e-6)))
    del gaussians.buffers["filter3d"]


@dataclass
class Mip3DFilter:
    """Keep the buffer `filter3d` up to date with the training cameras.

    Attributes:
        variance: The filter's variance in units of the squared sampling interval (the paper's `s`).
        every: Recompute every this many steps; the filter is also recomputed whenever the set changed.
    """

    variance: float = 0.2
    every: int = 100
    _at: int = -1  # the step it was computed at; -1 when the set has changed since

    def setup(self, run: Run) -> None:
        """Compute the first filter."""
        self._at = -1
        self.refresh(run)

    def forget(self) -> None:
        """The set changes: compute anew."""
        self._at = -1

    def refresh(self, run: Run) -> None:
        """Recompute the filter if the set changed, and on schedule."""
        if self._at >= 0 and (run.step % self.every or run.step == self._at):
            return
        g, scene = run.gaussians, run.scene
        means = g.params["means"].detach()
        viewmats, Ks = scene.viewmats.to(means), scene.Ks.to(means)
        rate = sampling_rate(means, viewmats, Ks, scene.sizes)
        centers, focal = scene.camera_centers().to(means), Ks[:, [0, 1], [0, 1]].amax(dim=-1)
        for rows in torch.nonzero(rate == 0)[:, 0].split(1 << 16):
            rate[rows] = (focal / torch.cdist(means[rows], centers).clamp_min(NEAR)).amax(dim=1)
        g.buffers["filter3d"] = self.variance**0.5 / rate
        self._at = run.step

    def state_dict(self) -> dict[str, Any]:
        """When the filter was computed (the filter itself is a buffer of the Gaussians)."""
        return {"at": self._at}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore `state_dict()`."""
        self._at = state["at"]

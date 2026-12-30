"""Per-view corrections learned with the scene: camera poses and image appearance.

`PoseRefinement` learns a small rigid correction of every training camera, for poses from SfM or a phone that
are a little off; it is applied as `viewmat <- exp(xi) @ viewmat` with `xi` in se(3), in the camera frame.

`AppearanceCorrection` learns a per-image affine colour transform `c <- A c + b` (`A` near identity), for
exposure and white-balance changes between photos. Without it the Gaussians absorb these changes as floaters
and view-dependent colour. Test views are rendered without a correction, as the training images differ in
appearance and no single one is the right one for a new view. `BilateralGrid` extends it to a transform that varies
over the image and with brightness.

Both have their own Adam optimiser. The fused tier has no gradient to the camera, so refined poses need another one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from camelsplat.data.view import se3_exp
from camelsplat.train.settings import EXTENT

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.data.view import View
    from camelsplat.train.run import Run


class _PerView:
    """Per-view parameters `[V, D]`, updated with Adam one row at a time.

    Only the rendered view's row has a gradient; a dense Adam would keep moving the other rows on their stale
    momentum, which slows and destabilises the fit. Each row has its own moments and step count instead.

    Attributes:
        params: The parameters.
        rows: Row of every training photo, by name.
        touched: Names of the photos that this step has used.
        term: Name of the penalty among the losses.
    """

    term = ""

    def __init__(
        self, lr: float, start: int, weight: float, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-15
    ) -> None:
        self.lr = lr
        self.start = start
        self.weight = weight
        self.betas = betas
        self.eps = eps
        self.params = self._m = self._v = self._t = torch.empty(0)
        self.rows: dict[str, int] = {}
        self.touched: set[str] = set()

    def _initial(self, views: int, device: torch.device) -> Tensor:
        raise NotImplementedError

    def _penalty(self, row: int) -> Tensor:
        raise NotImplementedError

    def setup(self, run: Run) -> None:
        names = run.scene.names
        self.rows, self.touched = {name: i for i, name in enumerate(names)}, set()
        self._reset(self._initial(len(names), run.gaussians.device))

    def _reset(self, params: Tensor) -> None:
        self.params = params.requires_grad_()
        self._m = torch.zeros_like(params)
        self._v = torch.zeros_like(params)
        self._t = torch.zeros(len(params), dtype=torch.long, device=params.device)

    def penalty(self, _: Run) -> dict[str, Tensor]:
        """The term that keeps the corrections small, as a mean over the photos of this step."""
        rows = sorted(self.rows[name] for name in self.touched)
        if not rows or not self.weight:
            return {}
        return {self.term: self.weight * torch.stack([self._penalty(row) for row in rows]).mean()}

    def clear_gradient(self) -> None:
        """Forget the gradient of a loss that no step was taken for."""
        self.params.grad = None

    @torch.no_grad()
    def take_step(self) -> None:
        """Adam for the rows of the photos of this step."""
        p, m, v, t, (b1, b2) = self.params, self._m, self._v, self._t, self.betas
        for i in sorted(self.rows[name] for name in self.touched):
            if p.grad is None:
                break
            grad = p.grad[i]
            t[i] += 1
            m[i] = b1 * m[i] + (1 - b1) * grad
            v[i] = b2 * v[i] + (1 - b2) * grad.square()
            step = int(t[i])
            p[i] -= self.lr * (m[i] / (1 - b1**step)) / ((v[i] / (1 - b2**step)).sqrt() + self.eps)
        p.grad = None
        self.touched = set()

    def state_dict(self) -> dict[str, Any]:
        return {"params": self.params.detach(), "m": self._m, "v": self._v, "t": self._t}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._reset(state["params"].clone())
        self._m, self._v, self._t = state["m"].clone(), state["v"].clone(), state["t"].clone()


class PoseRefinement(_PerView):
    """Learn a rigid correction of every training camera.

    Args:
        lr: Learning rate of the twists: at most `1e-4` radians per step, and as large a share of the distance between a
            camera and what it looks at (`run.extent / EXTENT`), whatever unit the scene comes in.
        start: First step at which the poses move; letting the scene settle first avoids fitting noise.
        weight: Weight of a penalty on the squared twist, which keeps views that see little from drifting.
    """

    term = "pose_opt"
    _units: Tensor  # [6], of a twist

    def __init__(self, lr: float = 1e-4, start: int = 500, weight: float = 1e-3) -> None:
        """See the class."""
        super().__init__(lr, start, weight)

    def setup(self, run: Run) -> None:
        """Start from no correction."""
        super().setup(run)
        self._units = self.params.new_tensor([run.extent / EXTENT] * 3 + [1.0] * 3)

    def _initial(self, views: int, device: torch.device) -> Tensor:
        return torch.zeros(views, 6, device=device)

    def _penalty(self, row: int) -> Tensor:
        return self.params[row].square().sum()

    def refined(self, view: View, step: int) -> View:
        """The view with its camera moved by its correction."""
        return view.moved(self._units * self.params[self.rows[view.name]]) if step >= self.start else view

    @torch.no_grad()
    def viewmats(self, viewmats: Tensor) -> Tensor:
        """The refined world-to-camera transforms of the training views `[V, 4, 4]`."""
        return se3_exp((self._units * self.params).to(viewmats)) @ viewmats


class _Colours(_PerView):
    """A correction of the rendered colours; `called` says whether the loss uses it at all."""

    called = False
    term = "appearance"

    def _apply(self, row: int, image: Tensor) -> Tensor:
        raise NotImplementedError

    def corrected(self, image: Tensor, name: str, step: int) -> Tensor:
        """The image `[H, W, 3]` in the colours of the photo `name`; it is part of the step if gradients are on."""
        self.called |= torch.is_grad_enabled()
        if step < self.start or name not in self.rows:
            return image
        if torch.is_grad_enabled():
            self.touched.add(name)
        return self._apply(self.rows[name], image)


class AppearanceCorrection(_Colours):
    """Learn an affine colour transform `A c + b` of every training image.

    Args:
        lr: Learning rate of `A` and `b`.
        start: First step at which the transforms move.
        weight: Weight of a penalty on `|A - I|^2 + |b|^2`, which keeps the scene from shifting its colours
            into the transforms (the mean over the views is not otherwise pinned down).
    """

    def __init__(self, lr: float = 1e-3, start: int = 1000, weight: float = 1e-2) -> None:
        """See the class."""
        super().__init__(lr, start, weight)

    def _initial(self, views: int, device: torch.device) -> Tensor:
        return torch.zeros(views, 12, device=device)  # the offset from the identity

    def _penalty(self, row: int) -> Tensor:
        return self.params[row].square().sum()

    def transform(self, row: int) -> tuple[Tensor, Tensor]:
        """`A [3, 3]` and `b [3]` of a training view."""
        p = self.params[row]
        return torch.eye(3, device=p.device) + p[:9].reshape(3, 3), p[9:]

    def _apply(self, row: int, image: Tensor) -> Tensor:
        a, b = self.transform(row)
        return image @ a.T + b


class BilateralGrid(_Colours):
    """Learn a per-image bilateral grid of affine colour transforms, for spatially varying ISP effects.

    Written from Wang et al. 2024 ("Bilateral Guided Radiance Field Processing"), section 3.3: every training
    image has a grid over `(x, y, luminance)` whose cells hold a `3 x 4` affine colour transform; each pixel
    applies the transform sliced trilinearly at its position and rendered luminance. A total-variation penalty
    on the grid keeps the transforms smooth, so they model vignetting, tone curves and local exposure but not
    scene content. As with `AppearanceCorrection`, test views are rendered without a grid. Grid size, learning rate and
    weight are those of gsplat's trainer (Apache-2.0).

    Args:
        size: Grid cells along `x`, `y` and luminance.
        lr: Learning rate of the grid.
        start: First step at which the grids move.
        tv_weight: Weight of the total-variation penalty.
    """

    def __init__(
        self, size: tuple[int, int, int] = (16, 16, 8), lr: float = 2e-3, start: int = 0, tv_weight: float = 10.0
    ) -> None:
        """See the class."""
        super().__init__(lr, start, tv_weight)
        self.size = size

    def _initial(self, views: int, device: torch.device) -> Tensor:
        x, y, z = self.size
        return torch.zeros(views, 12 * z * y * x, device=device)  # the offset from the identity

    def _penalty(self, row: int) -> Tensor:
        g = self.grid(row)
        return torch.stack([(g.diff(dim=d) ** 2).mean() for d in (1, 2, 3)]).sum()

    def grid(self, row: int) -> Tensor:
        """The affine transforms of a training view `[12, L, H, W]`, row-major `3 x 4` per cell."""
        x, y, z = self.size
        identity = torch.eye(3, 4, device=self.params.device).reshape(12, 1, 1, 1)
        return identity + self.params[row].reshape(12, z, y, x)

    def _apply(self, row: int, image: Tensor) -> Tensor:
        height, width = image.shape[:2]
        grid = self.grid(row).to(image.dtype)
        ys = torch.linspace(-1, 1, height, device=image.device, dtype=image.dtype)
        xs = torch.linspace(-1, 1, width, device=image.device, dtype=image.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        luma = image @ image.new_tensor([0.299, 0.587, 0.114])
        coords = torch.stack([gx, gy, 2 * luma.clamp(0, 1) - 1], dim=-1)  # grid_sample order: x, y, z
        affine = torch.nn.functional.grid_sample(
            grid[None], coords[None, None], mode="bilinear", padding_mode="border", align_corners=True
        )[0, :, 0]  # [12, H, W]
        affine = affine.permute(1, 2, 0).reshape(height, width, 3, 4)
        return (affine[..., :3] @ image[..., None])[..., 0] + affine[..., 3]

"""One camera with its photo: what every render and every step of a training run is about."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from collections.abc import Sequence


_SMALL_ANGLE2 = 1e-6  # below this squared angle the Taylor series is exact to float64


def _skew(v: Tensor) -> Tensor:
    zero = torch.zeros_like(v[..., 0])
    x, y, z = v.unbind(-1)
    return torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(*v.shape[:-1], 3, 3)


def se3_exp(xi: Tensor) -> Tensor:
    """Exponential map of twists `[..., 6]` (translation part first, then rotation) to transforms `[..., 4, 4]`.

    Differentiable at zero: the coefficients use their Taylor series below a small angle.
    """
    rho, omega = xi[..., :3], xi[..., 3:]
    theta2 = (omega * omega).sum(-1, keepdim=True)[..., None]
    theta = theta2.clamp_min(1e-12).sqrt()
    small = theta2 < _SMALL_ANGLE2
    a = torch.where(small, 1 - theta2 / 6, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(theta)) / theta2.clamp_min(1e-12))
    c = torch.where(small, 1 / 6 - theta2 / 120, (theta - torch.sin(theta)) / (theta2 * theta).clamp_min(1e-12))
    w = _skew(omega)
    w2 = w @ w
    eye = torch.eye(3, dtype=xi.dtype, device=xi.device).expand_as(w)
    rotation = eye + a * w + b * w2
    jacobian = eye + b * w + c * w2
    out = torch.zeros(*xi.shape[:-1], 4, 4, dtype=xi.dtype, device=xi.device)
    out[..., :3, :3] = rotation
    out[..., :3, 3] = (jacobian @ rho[..., None])[..., 0]
    out[..., 3, 3] = 1
    return out


def look_at(eye: Tensor, target: Tensor, up: Tensor) -> Tensor:
    """World-to-camera transform `[4, 4]` of a camera at `eye` looking at `target` (+z forward, +y down)."""
    forward = torch.nn.functional.normalize(target - eye, dim=0)
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, up), dim=0)
    down = torch.linalg.cross(forward, right)
    R = torch.stack([right, down, forward])
    viewmat = torch.eye(4, dtype=eye.dtype)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = -R @ eye
    return viewmat


@dataclass(frozen=True, eq=False)
class View:
    """A camera, and its photo if there is one. `dataclasses.replace(view, image=...)` makes a changed copy.

    Attributes:
        viewmat: World-to-camera transform `[4, 4]` (OpenCV convention: +z forward, +y down).
        K: Pinhole intrinsics `[3, 3]` in pixels.
        width: Image width.
        height: Image height.
        image: The photo `[height, width, 3]` in `[0, 1]`.
        name: The photo's name: what data of your own per photo is best kept by, as names survive `Scene.split`.
    """

    viewmat: Tensor
    K: Tensor
    width: int
    height: int
    image: Tensor | None = None
    name: str = ""

    def __post_init__(self) -> None:
        """Check the shapes: a batch of cameras `[1, 4, 4]` or a photo `[3, H, W]` would fail far from here, or not."""
        if self.viewmat.shape != (4, 4) or self.K.shape != (3, 3):
            got = f"{list(self.viewmat.shape)} and {list(self.K.shape)}"
            msg = f"a View is one camera: viewmat [4, 4] and K [3, 3], got {got}"
            raise ValueError(msg)
        photo, want = self.image, (self.height, self.width, 3)
        if photo is not None and not (photo.shape == want and photo.is_floating_point()):
            got = f"{photo.dtype} {list(photo.shape)}"
            msg = f"the photo of this View is {list(want)}, height first, as floats in [0, 1]; got {got}"
            raise ValueError(msg)

    @property
    def center(self) -> Tensor:
        """The camera's position in the scene `[3]`."""
        return -self.viewmat[:3, :3].T @ self.viewmat[:3, 3]

    def moved(self, xi: Tensor) -> View:
        """The view moved by a small rigid motion `[6]` in the camera's frame, translation first; differentiable."""
        return replace(self, viewmat=se3_exp(xi) @ self.viewmat.to(xi))

    @classmethod
    def look_at(
        cls,
        eye: Sequence[float] | Tensor,
        target: Sequence[float] | Tensor,
        up: Sequence[float] | Tensor,
        *,
        fov_y: float,
        width: int,
        height: int,
    ) -> View:
        """A camera at `eye` looking at `target`, with `fov_y` degrees from the top to the bottom of the image."""
        viewmat = look_at(*(torch.as_tensor(x, dtype=torch.float32).cpu() for x in (eye, target, up)))
        focal = height / 2 / math.tan(math.radians(fov_y) / 2)
        return cls(viewmat, torch.tensor([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]]), width, height)

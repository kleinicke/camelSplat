"""The rasteriser interface of the original 3DGS code, for code that was written against it.

    from camelsplat.compat.original import GaussianRasterizationSettings, GaussianRasterizer

replaces the import of these two names from `diff_gaussian_rasterization`. The names, shapes and meaning of the
arguments are those that gsplat's comparison wrapper `rasterization_inria_wrapper` uses (Apache-2.0); the code is
camelSplat's and calls camelSplat's renderer: the kernels for tensors on a CUDA device, the reference tier otherwise.

Forks of the original that return more (depth, opacity, features, absolute gradients) differ in what they return and
in which order. `render`, with the arguments of a rasteriser call, gives all of it by name instead of imitating each:

    out = rasterizer.render(means3D=..., means2D=..., ..., depth=True, extras={"semantics": features})
    out.image, out.alpha, out.depth, out.extras["semantics"]  # [H, W, 3], [H, W], [H, W], [H, W, E]

An option that is not covered raises. Different from the original as far as its public descriptions say, and to be
expected when numbers are compared: `rotations` are normalised here, and Gaussians are culled at the near plane of
`projmatrix` but not at its far plane.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

from camelsplat.ops import cuda, reference
from camelsplat.render import MIP_EPS2D

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.ops.reference import RenderOutput

_TOLERANCE = 1e-4  # relative; the matrices come in float32


@dataclass(frozen=True, kw_only=True)
class GaussianRasterizationSettings:
    """One camera and how to render it. Matrices are for row vectors: the transpose of the usual ones.

    Attributes:
        image_height: Image height.
        image_width: Image width.
        tanfovx: Tangent of half the horizontal field of view, `width / (2 fx)`.
        tanfovy: Tangent of half the vertical field of view.
        bg: Background colour `[3]`.
        scale_modifier: Factor on all scales.
        viewmatrix: World-to-camera transform `[4, 4]`, transposed. The render is differentiable in it.
        projmatrix: `viewmatrix @ P` `[4, 4]`, with `P` the transposed OpenGL-style projection matrix (z forward). Its
            near plane and, if it has one, its principal point offset are used.
        sh_degree: Active SH degree of `shs`.
        campos: Camera centre `[3]`; has to be the one of `viewmatrix`.
        prefiltered: Not supported.
        debug: Not supported.
    """

    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: Tensor
    scale_modifier: float
    viewmatrix: Tensor
    projmatrix: Tensor
    sh_degree: int
    campos: Tensor
    prefiltered: bool = False
    debug: bool = False


def _camera(s: GaussianRasterizationSettings) -> tuple[Tensor, Tensor, float]:
    """World-to-camera transform `[4, 4]`, intrinsics `[3, 3]` and near plane, after checking that they agree."""
    parts = [t.detach().reshape(-1) for t in (s.viewmatrix, s.projmatrix, s.campos)]
    view, full, campos = torch.cat(parts).to("cpu", torch.float64).split([16, 16, 3])  # one transfer
    view, full = view.reshape(4, 4), full.reshape(4, 4)
    centre = -view[:3, :3] @ view[3, :3]
    if float((campos - centre).norm()) > _TOLERANCE * (1.0 + float(centre.norm())):
        msg = f"campos {campos.tolist()} is not the centre of the camera of viewmatrix, {centre.tolist()}"
        raise NotImplementedError(msg)
    P = torch.linalg.solve(view, full)
    pinhole = P.clone()
    pinhole[:2], pinhole[2, 3], pinhole[3, [0, 1, 3]] = 0.0, 1.0, 0.0
    pinhole[0, 0], pinhole[1, 1] = 1.0 / s.tanfovx, 1.0 / s.tanfovy
    near = -float(P[3, 2] / P[2, 2])
    if float((P - pinhole).abs().max()) > _TOLERANCE * (1.0 + float(view[3, :3].norm())) or not near > 0.0:
        msg = "viewmatrix, projmatrix, tanfovx and tanfovy do not describe one pinhole camera"
        raise ValueError(msg)
    half_w, half_h = 0.5 * s.image_width, 0.5 * s.image_height
    K = [
        [half_w / s.tanfovx, 0.0, half_w * (1.0 + float(P[2, 0]))],
        [0.0, half_h / s.tanfovy, half_h * (1.0 + float(P[2, 1]))],
        [0.0, 0.0, 1.0],
    ]
    return s.viewmatrix.T, torch.tensor(K, dtype=s.viewmatrix.dtype, device=s.viewmatrix.device), near


def uses_kernels(means: Tensor) -> bool:
    """Whether the kernel tier renders: for tensors on a CUDA device."""
    return means.is_cuda


def render_arguments(
    s: GaussianRasterizationSettings,
    n_scales: int,
    *,
    means3D: Tensor,
    means2D: Tensor | None,
    opacities: Tensor,
    shs: Tensor | tuple[Tensor, Tensor] | None = None,
    colors_precomp: Tensor | None = None,
    scales: Tensor | None = None,
    rotations: Tensor | None = None,
    cov3D_precomp: Tensor | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """The arguments of a rasteriser call as those of `camelsplat.ops.*.render`: positional ones and options."""
    unsupported = {"prefiltered": s.prefiltered, "debug": s.debug, "cov3D_precomp": cov3D_precomp is not None}
    if used := [name for name, value in unsupported.items() if value]:
        msg = f"camelsplat.compat.original: {used[0]} is not implemented"
        raise NotImplementedError(msg)
    if scales is None or rotations is None or scales.shape[-1] != n_scales:
        msg = f"needs rotations [N, 4] and scales [N, {n_scales}]"
        raise ValueError(msg)
    if (shs is None) == (colors_precomp is None):
        msg = "give either shs or colors_precomp"
        raise ValueError(msg)
    given = cast("Tensor", colors_precomp)[:, None] if shs is None else shs
    rows = given if isinstance(given, tuple) else (given,)
    n_rows = sum(t.shape[1] for t in rows)
    if shs is not None and (s.sh_degree + 1) ** 2 > n_rows:
        msg = f"sh_degree {s.sh_degree} needs {(s.sh_degree + 1) ** 2} coefficients, got {n_rows}"
        raise ValueError(msg)
    viewmat, K, near = _camera(s)
    shift = None
    if means2D is not None and means2D.requires_grad:
        shift = means2D[:, :2] * means2D.new_tensor([0.5 * s.image_width, 0.5 * s.image_height])
        shift = shift - shift.detach()  # zero: only its gradient counts
    if s.scale_modifier != 1.0:
        scales = scales * s.scale_modifier
    if uses_kernels(means3D):  # it takes the first SH row (or the colours) and the others, or all in one
        colors = (rows[0], rows[1] if len(rows) > 1 else None)
    else:
        colors = (colors_precomp if shs is None else torch.cat(rows, dim=1),)
    scene = (means3D, rotations, scales, opacities.reshape(len(means3D)), *colors)
    options = {"sh_degree": None if shs is None else s.sh_degree, "background": s.bg, "near": near, "shift": shift}
    return (*scene, viewmat, K, s.image_width, s.image_height), options


@dataclass(frozen=True)
class GaussianRasterizer:
    """Renders 3D Gaussians: a call returns `(image [3, H, W], radii [N])`.

    `radii` are in pixels, `0` for Gaussians outside the view. After `backward()`, `means2D.grad[:, :2]` holds the
    screen-space gradient of every Gaussian that densification reads, for an image that spans `[-1, 1]`.
    """

    raster_settings: GaussianRasterizationSettings

    def __call__(self, **primitives: Any) -> tuple[Tensor, Tensor]:  # noqa: ANN401
        """Render; the arguments are the `primitives` of `render`."""
        out = self.render(**primitives)
        return out.image.permute(2, 0, 1), out.radii

    def render(
        self,
        *,
        depth: bool = False,
        extras: dict[str, Tensor] | None = None,
        absgrad: bool = False,
        antialiased: bool = False,
        **primitives: Any,  # noqa: ANN401
    ) -> RenderOutput:
        """The same render with everything camelSplat gives, by name.

        Args:
            depth: Also render the blended depth (`RenderOutput.depth`; divided by `alpha` the expected depth).
            extras: Named per-Gaussian values `[N, E]` to blend like the colour (`RenderOutput.extras`).
            absgrad: Collect the absolute per-pixel gradients of AbsGS (`RenderOutput.means2d_abs`, in pixels).
            antialiased: The Mip-Splatting 2D filter, as in `camelsplat.render`.
            **primitives: The arguments of the original's call: `means3D` `[N, 3]`; `means2D` `[N, 3]`, which
                receives the screen-space gradient and moves nothing; `opacities` `[N, 1]`; `shs` `[N, K, 3]` or
                `colors_precomp` `[N, 3]`; `scales` `[N, 3]` and `rotations` `[N, 4]` `(w, x, y, z)`, all activated.
                `shs` may also be a pair, the first row `[N, 1, 3]` and the others, which saves the caller joining
                them in every step. `cov3D_precomp` is not supported.
        """
        args, options = render_arguments(self.raster_settings, 3, **primitives)
        eps2d = MIP_EPS2D if antialiased else reference.EPS2D
        options |= {"extras": extras, "absgrad": absgrad, "antialiased": antialiased, "eps2d": eps2d}
        if uses_kernels(args[0]):
            return cuda.render(*args, depth=depth, **options)
        return reference.render(*args, **options)

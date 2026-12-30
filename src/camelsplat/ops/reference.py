"""Reference tier: 3D Gaussian splatting in plain PyTorch.

Slow, readable, differentiable through autograd, and device-agnostic (CPU, MPS, CUDA; float32 or float64). It is the
ground truth the kernel tiers are tested against, and the place to prototype a change before it becomes a kernel.

Provenance: written for camelSplat from the papers, no code taken from any implementation.

- Projection (EWA splatting, local affine approximation): Zwicker et al., "EWA Splatting", 2002, section 4;
  Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering", 2023, eq. 5-6.
- Blending: Kerbl et al. 2023, eq. 2-3, with the constants its section 6 and appendix C name (opacity cap 0.99,
  alpha threshold 1/255, stop at transmittance 1e-4).
- Spherical harmonics: the real basis up to degree 3, constants from the closed forms, in the sign and ordering
  convention of the common 3DGS PLY layout so files stay interchangeable.
- Left open there and set as in gsplat (Apache-2.0): the near and far planes, the 0.3 px^2 added to every 2D covariance
  (also stated by Yu et al., "Mip-Splatting", 2024, section 6.1), and the Jacobian clamped 0.15 image sizes outside.

Conventions: cameras look along +z (OpenCV / COLMAP), `viewmat` maps world to camera, pixel centres are at `+0.5`,
images are `[H, W, C]`. Inputs are activated values (positive scales, opacities in `[0, 1]`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor

EPS2D = 0.3  # 3DGS's screen-space low-pass, in px^2
ALPHA_MAX = 0.99  # opacity cap per Gaussian and pixel: keeps `1 - alpha` away from zero
ALPHA_MIN = 1.0 / 255.0  # contributions below this are skipped
TRANSMITTANCE_MIN = 1e-4  # blending stops before transmittance would fall to this

_SQRT_PI = math.sqrt(math.pi)
# Real spherical harmonics constants; each list is ordered m = -l .. l.
_SH_C0 = 1.0 / (2.0 * _SQRT_PI)
_SH_C1 = math.sqrt(3.0) / (2.0 * _SQRT_PI)
_SH_C2 = (
    math.sqrt(15.0) / (2.0 * _SQRT_PI),
    -math.sqrt(15.0) / (2.0 * _SQRT_PI),
    math.sqrt(5.0) / (4.0 * _SQRT_PI),
    -math.sqrt(15.0) / (2.0 * _SQRT_PI),
    math.sqrt(15.0) / (4.0 * _SQRT_PI),
)
_SH_C3 = (
    -math.sqrt(35.0 / (2.0 * math.pi)) / 4.0,
    math.sqrt(105.0 / math.pi) / 2.0,
    -math.sqrt(21.0 / (2.0 * math.pi)) / 4.0,
    math.sqrt(7.0 / math.pi) / 4.0,
    -math.sqrt(21.0 / (2.0 * math.pi)) / 4.0,
    math.sqrt(105.0 / math.pi) / 4.0,
    -math.sqrt(35.0 / (2.0 * math.pi)) / 4.0,
)
MAX_SH_DEGREE = 3


def quat_to_rotmat(quats: Tensor) -> Tensor:
    """Rotation matrices `[N, 3, 3]` from quaternions `[N, 4]` in `(w, x, y, z)` order (normalised here)."""
    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    rows = (
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    )
    return torch.stack(rows, dim=-1).reshape(*quats.shape[:-1], 3, 3)


def covariance_3d(scales: Tensor, quats: Tensor) -> Tensor:
    """World-space covariances `[N, 3, 3]`: `R S S^T R^T` (3DGS eq. 6)."""
    M = quat_to_rotmat(quats) * scales[..., None, :]
    return M @ M.transpose(-1, -2)


def sh_basis(degree: int, dirs: Tensor) -> Tensor:
    """Real spherical harmonics basis `[N, (degree + 1)^2]` for unit directions `[N, 3]`."""
    if not 0 <= degree <= MAX_SH_DEGREE:
        msg = f"SH degree must be in 0..{MAX_SH_DEGREE}, got {degree}"
        raise ValueError(msg)
    x, y, z = dirs.unbind(-1)
    out = [torch.full_like(x, _SH_C0)]
    if degree >= 1:
        out += [-_SH_C1 * y, _SH_C1 * z, -_SH_C1 * x]
    if degree >= 2:  # noqa: PLR2004
        xx, yy, zz = x * x, y * y, z * z
        out += [
            _SH_C2[0] * x * y,
            _SH_C2[1] * y * z,
            _SH_C2[2] * (2 * zz - xx - yy),
            _SH_C2[3] * x * z,
            _SH_C2[4] * (xx - yy),
        ]
        if degree >= 3:  # noqa: PLR2004
            out += [
                _SH_C3[0] * y * (3 * xx - yy),
                _SH_C3[1] * x * y * z,
                _SH_C3[2] * y * (4 * zz - xx - yy),
                _SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
                _SH_C3[4] * x * (4 * zz - xx - yy),
                _SH_C3[5] * z * (xx - yy),
                _SH_C3[6] * x * (xx - 3 * yy),
            ]
    return torch.stack(out, dim=-1)


def sh_to_color(degree: int, dirs: Tensor, coeffs: Tensor) -> Tensor:
    """View-dependent colours `[N, C]` from SH coefficients `[N, K, C]` (`K >= (degree + 1)^2`).

    `dirs` `[N, 3]` point from the camera to each Gaussian and need not be normalised. The result is
    `max(SH + 0.5, 0)`, the 3DGS colour convention.
    """
    basis = sh_basis(degree, torch.nn.functional.normalize(dirs, dim=-1))
    color = (basis[..., None] * coeffs[:, : basis.shape[-1]]).sum(dim=1)
    return (color + 0.5).clamp_min(0.0)


@dataclass(frozen=True)
class Projection:
    """Gaussians projected into one pinhole camera.

    Attributes:
        means2d: Pixel coordinates `[N, 2]`.
        depths: Camera-space z `[N]`.
        conics: Inverse 2D covariances as `(a, b, c)` with `a x^2 + 2 b x y + c y^2` `[N, 3]`.
        radii: Screen-space radius in pixels (three standard deviations), `0` for culled Gaussians `[N]`, int64.
        compensation: `sqrt(det(cov2d) / det(cov2d + eps2d I))` `[N]`, the opacity factor for anti-aliased rendering.
    """

    means2d: Tensor
    depths: Tensor
    conics: Tensor
    radii: Tensor
    compensation: Tensor


def project_pinhole(
    means: Tensor,
    covars: Tensor,
    viewmat: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    near: float = 0.01,
    far: float = 1e10,
    eps2d: float = 0.3,
) -> Projection:
    """Project 3D Gaussians into a pinhole camera with the local affine (EWA) approximation.

    Args:
        means: Centres `[N, 3]` in world space.
        covars: Covariances `[N, 3, 3]` in world space.
        viewmat: World-to-camera transform `[4, 4]`.
        K: Intrinsics `[3, 3]`.
        width: Image width in pixels.
        height: Image height in pixels.
        near: Gaussians with a centre closer than this are culled.
        far: Gaussians with a centre farther than this are culled.
        eps2d: Added to the diagonal of the 2D covariance (a one-pixel low-pass filter; 3DGS uses 0.3).
    """
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    mean_c = means @ R.T + t
    x, y, z = mean_c.unbind(-1)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    in_front = z > near
    zs = torch.where(in_front, z, torch.ones_like(z))  # culled anyway; avoids inf / nan gradients

    # The affine approximation degrades far outside the frustum: evaluate the Jacobian at a clamped position.
    margin_x, margin_y = 0.15 * width / fx, 0.15 * height / fy
    tx = zs * torch.clamp(x / zs, -(cx / fx + margin_x), (width - cx) / fx + margin_x)
    ty = zs * torch.clamp(y / zs, -(cy / fy + margin_y), (height - cy) / fy + margin_y)
    zero = torch.zeros_like(zs)
    J = torch.stack([fx / zs, zero, -fx * tx / zs**2, zero, fy / zs, -fy * ty / zs**2], dim=-1).reshape(-1, 2, 3)
    M = J @ R
    cov2d = M @ covars @ M.transpose(-1, -2)

    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det_raw = a * c - b * b
    a, c = a + eps2d, c + eps2d
    det = a * c - b * b
    ok = in_front & (z < far) & (det > 0)
    det = torch.where(ok, det, torch.ones_like(det))
    conics = torch.stack([c / det, -b / det, a / det], dim=-1)
    compensation = torch.sqrt((det_raw / det).clamp_min(1e-12))  # the root of 0 has no finite gradient

    means2d = torch.stack([fx * x / zs + cx, fy * y / zs + cy], dim=-1)
    mid = 0.5 * (a + c)
    lambda_max = mid + torch.sqrt((mid * mid - det).clamp_min(0.0))
    radius = torch.ceil(3.0 * torch.sqrt(lambda_max.detach()))
    mx, my = means2d.detach().unbind(-1)
    on_screen = (mx + radius > 0) & (mx - radius < width) & (my + radius > 0) & (my - radius < height)
    radii = torch.where(ok & on_screen, radius, torch.zeros_like(radius)).to(torch.int64)
    return Projection(means2d=means2d, depths=z, conics=conics, radii=radii, compensation=compensation)


@dataclass(frozen=True)
class Raster:
    """Output of `rasterize`.

    Attributes:
        image: Blended per-Gaussian values `[H, W, C]` (no background).
        alpha: Accumulated opacity `[H, W]`; the final transmittance is `1 - alpha`.
        depth: Blended depth `sum(w_i z_i)` `[H, W]` (divide by `alpha` for the expected depth).
        max_weight: Largest blending weight of each Gaussian over all pixels `[N]` (no gradient).
        contribution: Sum of each Gaussian's blending weights over all pixels `[N]` (no gradient).
    """

    image: Tensor
    alpha: Tensor
    depth: Tensor
    max_weight: Tensor
    contribution: Tensor


def _tile_lists(
    means2d: Tensor, radii: Tensor, depths: Tensor, tiles_x: int, tiles_y: int, tile_size: int
) -> tuple[Tensor, Tensor]:
    """Gaussian ids sorted by (tile, depth) and the number of Gaussians per tile."""
    r = radii.to(means2d.dtype)
    x0 = ((means2d[:, 0] - r) / tile_size).floor().clamp(0, tiles_x).long()
    x1 = ((means2d[:, 0] + r) / tile_size).ceil().clamp(0, tiles_x).long()
    y0 = ((means2d[:, 1] - r) / tile_size).floor().clamp(0, tiles_y).long()
    y1 = ((means2d[:, 1] + r) / tile_size).ceil().clamp(0, tiles_y).long()
    span_x = x1 - x0
    n = torch.where(radii > 0, span_x * (y1 - y0), torch.zeros_like(span_x))
    gid = torch.repeat_interleave(torch.arange(len(n), device=n.device), n)
    k = torch.arange(len(gid), device=n.device) - (torch.cumsum(n, 0) - n)[gid]
    tile = (y0[gid] + k // span_x[gid]) * tiles_x + x0[gid] + k % span_x[gid]
    by_depth = torch.argsort(depths[gid], stable=True)
    order = by_depth[torch.argsort(tile[by_depth], stable=True)]
    return gid[order], torch.bincount(tile, minlength=tiles_x * tiles_y)


def _tile_pixels(
    tiles_x: int, tiles_y: int, tile_size: int, dtype: torch.dtype, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Top-left corner of every tile `[T, 2]` and the pixel centres inside a tile relative to it `[P, 2]`."""
    ramp = torch.arange(tile_size, device=device, dtype=dtype) + 0.5
    offsets = torch.stack(torch.meshgrid(ramp, ramp, indexing="xy"), dim=-1).reshape(-1, 2)
    tile_ids = torch.arange(tiles_x * tiles_y, device=device)
    origins = torch.stack([tile_ids % tiles_x, tile_ids // tiles_x], dim=-1).to(dtype) * tile_size
    return origins, offsets


def _absgrad_hook(absgrad: Tensor, g: Tensor) -> Callable[[Tensor], None]:
    """A hook for the pixel offsets `[B, P, K, 2]`: sums the absolute gradient over pixels into `absgrad` by id `g`."""

    def hook(grad: Tensor) -> None:
        absgrad.index_add_(0, g.reshape(-1), grad.abs().sum(dim=1).reshape(-1, 2))

    return hook


# Per tile batch: Gaussian ids `[B, K]` and pixel centres `[B, P, 2]` to the exponent `sigma` of the falloff
# `exp(-sigma)` `[B, P, K]` (negative: no contribution) and the depth, per Gaussian `[B, K]` or per pixel `[B, P, K]`.
Footprint = Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]


def conic_footprint(means2d: Tensor, conics: Tensor, depths: Tensor, absgrad: Tensor | None = None) -> Footprint:
    """The footprint of projected 3D Gaussians: `sigma = 0.5 d^T Q d` around the centre, one depth each."""

    def footprint(g: Tensor, pix: Tensor) -> tuple[Tensor, Tensor]:
        d = pix[:, :, None, :] - means2d[g][:, None, :, :]  # [B, P, K, 2]
        if absgrad is not None and d.requires_grad:
            d.register_hook(_absgrad_hook(absgrad, g))
        q = conics[g][:, None, :, :]
        sigma = 0.5 * (q[..., 0] * d[..., 0] ** 2 + q[..., 2] * d[..., 1] ** 2) + q[..., 1] * d[..., 0] * d[..., 1]
        return sigma, depths[g]

    return footprint


def rasterize(
    means2d: Tensor,
    conics: Tensor,
    values: Tensor,
    opacities: Tensor,
    depths: Tensor,
    radii: Tensor,
    width: int,
    height: int,
    *,
    tile_size: int = 16,
    max_elements: int = 1 << 24,
    absgrad: Tensor | None = None,
) -> Raster:
    """Blend depth-sorted 2D Gaussians front to back (3DGS eq. 3).

    Per pixel `p`, with the Gaussians sorted by depth: `alpha_i = min(0.99, o_i exp(-0.5 d^T Q_i d))`,
    `T_i = prod_{j<i} (1 - alpha_j)`, weight `w_i = alpha_i T_i`. Gaussians with `alpha_i < 1/255` are skipped and
    blending stops before `T` would fall to `1e-4`.

    Gaussians are binned into tiles as in the kernels; tiles are processed in batches of similar length, so the
    result does not depend on `tile_size` or `max_elements` beyond float rounding.

    Args:
        means2d: Pixel coordinates `[N, 2]`.
        conics: Inverse 2D covariances `[N, 3]`.
        values: Values to blend, any channel count `[N, C]`.
        opacities: Opacities in `[0, 1]` `[N]`.
        depths: Camera-space depths `[N]`, the sort key.
        radii: Pixel radii `[N]`; `0` culls a Gaussian.
        width: Image width.
        height: Image height.
        tile_size: Tile edge in pixels.
        max_elements: Upper bound for `tiles x pixels x Gaussians` per batch (memory against speed).
        absgrad: Optional buffer `[N, 2]`. Each `backward()` adds the per-pixel absolute gradient of `means2d` to
            it (the AbsGS densification signal: gradients of opposite sign over a Gaussian's pixels do not
            cancel); it is an output, not part of the graph.
    """
    dtype, device = means2d.dtype, means2d.device
    n_gauss, channels = values.shape
    tiles_x, tiles_y = math.ceil(width / tile_size), math.ceil(height / tile_size)
    n_tiles, n_pix = tiles_x * tiles_y, tile_size * tile_size
    gids, counts = _tile_lists(means2d.detach(), radii, depths.detach(), tiles_x, tiles_y, tile_size)
    starts = torch.cumsum(counts, 0) - counts

    origins, offsets = _tile_pixels(tiles_x, tiles_y, tile_size, dtype, device)
    own = conic_footprint(means2d, conics, depths, absgrad)

    by_count = torch.argsort(counts, descending=True)
    n_used = int((counts > 0).sum())
    max_weight = torch.zeros(n_gauss, dtype=dtype, device=device)
    contribution = torch.zeros(n_gauss, dtype=dtype, device=device)
    chunks: list[Tensor] = []
    extra = 2
    done = 0
    while done < n_used:
        k_max = int(counts[by_count[done]])
        tiles = by_count[done : done + max(1, max_elements // (k_max * n_pix))]
        tiles = tiles[counts[tiles] > 0]
        done += len(tiles)
        slot = torch.arange(k_max, device=device)
        filled = slot[None, :] < counts[tiles, None]  # [B, K]
        g = gids[(starts[tiles, None] + slot[None, :]).clamp_max(len(gids) - 1)]  # [B, K]

        pix = origins[tiles, None, :] + offsets[None, :, :]  # [B, P, 2]
        sigma, z = own(g, pix)
        z = z[:, None, :] if z.dim() == 2 else z  # [B, 1 or P, K]  # noqa: PLR2004
        alpha = (opacities[g][:, None, :] * torch.exp(-sigma)).clamp_max(ALPHA_MAX)
        # Tiles overhang the image at the right and bottom edge; those pixels must not count in the statistics.
        keep = (pix[..., 0] < width) & (pix[..., 1] < height)  # [B, P]
        keep = keep[:, :, None] & (alpha >= ALPHA_MIN) & (sigma >= 0) & filled[:, None, :]
        alpha = torch.where(keep, alpha, torch.zeros_like(alpha))
        t_after = torch.cumprod(1.0 - alpha, dim=-1)
        t_before = torch.cat([torch.ones_like(t_after[..., :1]), t_after[..., :-1]], dim=-1)
        weights = alpha * t_before * (t_after > TRANSMITTANCE_MIN)  # [B, P, K]

        blended = weights @ values[g]  # [B, P, C]
        columns = [(weights * z).sum(dim=-1), weights.sum(dim=-1)]
        chunks.append(torch.cat([blended, torch.stack(columns, dim=-1)], dim=-1))

        with torch.no_grad():
            flat = g.reshape(-1)
            contribution.index_add_(0, flat, weights.sum(dim=1).reshape(-1))
            max_weight.scatter_reduce_(0, flat, weights.amax(dim=1).reshape(-1), reduce="amax")

    out = torch.zeros(n_tiles, n_pix, channels + extra, dtype=dtype, device=device)
    if chunks:
        out = out.index_copy(0, by_count[:n_used], torch.cat(chunks, dim=0))
    out = out.reshape(tiles_y, tiles_x, tile_size, tile_size, channels + extra).permute(0, 2, 1, 3, 4)
    out = out.reshape(tiles_y * tile_size, tiles_x * tile_size, channels + extra)[:height, :width]
    return Raster(
        image=out[..., :channels],
        depth=out[..., channels],
        alpha=out[..., channels + 1],
        max_weight=max_weight,
        contribution=contribution,
    )


@dataclass(frozen=True)
class RenderOutput:
    """One rendered view.

    Attributes:
        image: Colour `[H, W, C]`, composited over the background if one was given.
        alpha: Accumulated opacity `[H, W]`; `1 - alpha` is the final transmittance.
        depth: Blended depth `sum(w_i z_i)` `[H, W]`; `depth / alpha` is the expected depth. `None` from a
            backend that does not render it (so is each of the other optional fields).
        means2d: Projected centres `[N, 2]`. A non-leaf tensor with `retain_grad()` set when it requires grad, so
            densification can read `means2d.grad` after `backward()`.
        radii: Pixel radii `[N]`, `0` for Gaussians outside the view.
            From a kernel tier `means2d` and `depths` have a value only where `radii > 0`.
        depths: Camera-space depths `[N]`.
        max_weight: Largest blending weight per Gaussian `[N]`; only the reference tier has it.
        contribution: Summed blending weight per Gaussian `[N]`; `> 0` means the Gaussian is visible in this view. Only
            the reference tier has it; elsewhere it is the gradient of an extra of ones (docs/experiments.md, 4).
        extras: Further per-Gaussian values blended like the colour, `[H, W, E]` under the name they were passed
            with (normals, features); no background behind them.
        means2d_abs: With `absgrad`: a buffer `[N, 2]` that `backward()` fills with the per-pixel absolute
            gradient of `means2d`.
        tape: What the fused tier keeps for the backward half of a step.
    """

    image: Tensor
    alpha: Tensor
    depth: Tensor | None
    means2d: Tensor
    radii: Tensor
    depths: Tensor
    max_weight: Tensor | None
    contribution: Tensor | None
    extras: dict[str, Tensor] = field(default_factory=dict)
    means2d_abs: Tensor | None = None
    tape: object = None


def render(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    colors: Tensor,
    viewmat: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    sh_degree: int | None = None,
    background: Tensor | None = None,
    antialiased: bool = False,
    near: float = 0.01,
    far: float = 1e10,
    eps2d: float = 0.3,
    tile_size: int = 16,
    max_elements: int = 1 << 24,
    extras: dict[str, Tensor] | None = None,
    absgrad: bool = False,
    shift: Tensor | None = None,
) -> RenderOutput:
    """Render 3D Gaussians into one pinhole camera.

    Args:
        means: Centres `[N, 3]`.
        quats: Rotations as `(w, x, y, z)` quaternions `[N, 4]` (normalised here).
        scales: Standard deviations along the local axes `[N, 3]`.
        opacities: Opacities in `[0, 1]` `[N]`.
        colors: Per-Gaussian values `[N, C]`, or SH coefficients `[N, K, C]` when `sh_degree` is given.
        viewmat: World-to-camera transform `[4, 4]`.
        K: Intrinsics `[3, 3]`.
        width: Image width.
        height: Image height.
        sh_degree: Evaluate `colors` as spherical harmonics up to this degree.
        background: Colour `[C]` composited behind the Gaussians.
        antialiased: Scale opacities by the projection's `compensation` (the Mip-Splatting 2D filter).
        near: Near plane.
        far: Far plane.
        eps2d: Screen-space low-pass added to the 2D covariance.
        tile_size: Tile edge in pixels.
        max_elements: Memory bound of the rasteriser, see `rasterize`.
        extras: Named per-Gaussian values `[N, E]` to blend next to the colour (`RenderOutput.extras`).
        absgrad: Collect the per-pixel absolute gradient of `means2d` (`RenderOutput.means2d_abs`).
        shift: Zero-valued `[N, 2]`: a displacement of every projected centre in pixels. Its gradient is that of
            `means2d`, for callers that bring the tensor they read the densification signal from.
    """
    proj = project_pinhole(
        means, covariance_3d(scales, quats), viewmat, K, width, height, near=near, far=far, eps2d=eps2d
    )
    if sh_degree is not None:
        cam_pos = -viewmat[:3, :3].T @ viewmat[:3, 3]
        colors = sh_to_color(sh_degree, means - cam_pos, colors)
    if antialiased:
        opacities = opacities * proj.compensation
    means2d = proj.means2d if shift is None else proj.means2d + shift
    if means2d.requires_grad:
        means2d.retain_grad()
    extras = extras or {}
    means2d_abs = torch.zeros_like(means2d, requires_grad=False) if absgrad else None
    channels = colors.shape[-1]
    ras = rasterize(
        means2d,
        proj.conics,
        torch.cat([colors, *extras.values()], dim=-1) if extras else colors,
        opacities,
        proj.depths,
        proj.radii,
        width,
        height,
        tile_size=tile_size,
        max_elements=max_elements,
        absgrad=means2d_abs,
    )
    image = ras.image[..., :channels]
    blended = dict(
        zip(extras, ras.image[..., channels:].split([e.shape[-1] for e in extras.values()], dim=-1), strict=True)
    )
    if background is not None:
        image = image + (1.0 - ras.alpha[..., None]) * background
    return RenderOutput(
        image=image,
        alpha=ras.alpha,
        depth=ras.depth,
        means2d=means2d,
        radii=proj.radii,
        depths=proj.depths,
        max_weight=ras.max_weight,
        contribution=ras.contribution,
        extras=blended,
        means2d_abs=means2d_abs,
    )

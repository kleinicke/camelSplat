"""`rasterization()` with the call signature of gsplat, for code that was written against gsplat.

    from camelsplat.compat.gsplat import rasterization
    colors, alphas, meta = rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height)

Covered: 3D Gaussians (rotations and scales, or covariances), batches of scenes, pinhole cameras, colours as SH
coefficients or as given, with any number of channels, extra signals, a background, colour and depth render modes,
the classic and the anti-aliased rasterizer, and AbsGS gradients. `meta` carries what gsplat's densification strategies
read (`means2d` with its gradient, `radii`, `gaussian_ids`, `width`, `height`, `n_cameras`), packed or not, so
`gsplat.strategy.DefaultStrategy` and `MCMCStrategy` and trainers built on them, such as nerfstudio's splatfacto, run
unchanged on camelSplat's renderer. An option outside of that raises `NotImplementedError` and never falls back to
something else without saying so. Only the signature follows gsplat; the code is camelSplat's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, Literal

import torch

from camelsplat.ops import cuda, reference

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

_CHANNELS = 3  # of the colours that the kernels evaluate from SH
_MODES = ("RGB", "D", "ED", "RGB+D", "RGB+ED")
_IGNORED = frozenset({"channel_chunk"})  # gsplat options without an effect on the result, accepted with any value
# gsplat options whose default is accepted; another value is not implemented.
_DEFAULTS: dict[str, Any] = {
    "sparse_grad": False,
    "distributed": False,
    "camera_model": "pinhole",
    "segmented": False,
    "with_ut": False,
    "with_eval3d": False,
    "return_normals": False,
    "global_z_order": True,
    "rays": None,
    "radial_coeffs": None,
    "tangential_coeffs": None,
    "thin_prism_coeffs": None,
    "ftheta_coeffs": None,
    "lidar_coeffs": None,
    "external_distortion_coeffs": None,
    "rolling_shutter": None,
    "viewmats_rs": None,
    "ut_params": None,
    "extra_signals_sh_degree": None,
    "renderer_config": None,
}


def _check(
    options: dict[str, Any],
    means: Tensor,
    colors: Tensor | tuple[Tensor, Tensor] | None,
    tile_size: int,
    backend: str | None,
    *,
    sh_degree: int | None,
    render_mode: str,
    rasterize_mode: str,
) -> bool:
    """Refuse what is not covered; returns whether the kernels render."""
    if unknown := sorted(set(options) - _IGNORED - set(_DEFAULTS)):
        msg = f"rasterization() got an unexpected keyword argument {unknown[0]!r}"
        raise TypeError(msg)
    if backend is None:
        backend = "cuda" if means.is_cuda else "reference"
    if backend not in ("cuda", "reference"):
        msg = f"backend is 'cuda' or 'reference'; got {backend!r}"
        raise ValueError(msg)
    if (colors is None and "RGB" in render_mode) or (isinstance(colors, tuple) and sh_degree is None):
        msg = f"render_mode={render_mode!r} needs colors" if colors is None else "a pair of colors needs sh_degree"
        raise ValueError(msg)
    kernels = backend == "cuda"
    changed = [
        f"{k}={v!r}" for k, v in options.items() if k in _DEFAULTS and v is not _DEFAULTS[k] and v != _DEFAULTS[k]
    ]
    changed += [] if render_mode in _MODES else [f"render_mode={render_mode!r}"]
    changed += [] if rasterize_mode in ("classic", "antialiased") else [f"rasterize_mode={rasterize_mode!r}"]
    if kernels and tile_size != cuda.TILE_SIZE:
        changed.append(f'tile_size={tile_size} with the kernels (backend="reference" has it)')
    if kernels and sh_degree is not None and colors is not None:
        channels = (colors[0] if isinstance(colors, tuple) else colors).shape[-1]
        if channels != _CHANNELS:
            changed.append(f'SH of {channels} channels with the kernels (backend="reference" has it)')
    if changed:
        msg = f"camelsplat.compat.gsplat.rasterization: {changed[0]} is not implemented"
        raise NotImplementedError(msg)
    return kernels


def _per_view(t: Tensor | None, dims: int, n_batches: int, n_cameras: int) -> list[Any]:
    """`t` with `dims` dimensions per scene (or per camera, if it has one more) as one tensor (or `None`) per view."""
    if t is None:
        return [t] * (n_batches * n_cameras)
    rows = [t] if t.ndim == dims else list(t.flatten(0, -dims - 1).unbind())  # one scene: passed on as it is
    if len(rows) not in (n_batches, n_batches * n_cameras):
        msg = f"{list(t.shape)} does not fit {n_batches} scene(s) with {n_cameras} camera(s)"
        raise ValueError(msg)
    return [rows[view * len(rows) // (n_batches * n_cameras)] for view in range(n_batches * n_cameras)]


@dataclass
class _Projected:
    """One view's projection, with what its raster pass needs, of all Gaussians or of those with the indices `ids`."""

    means2d: Tensor
    radii: Tensor  # [N, 2] int32, per image axis
    depths: Tensor
    conics: Tensor
    opacities: Tensor
    visible: Tensor  # [N] bool, of all Gaussians
    ids: Tensor | None = None

    def rows(self, t: Tensor) -> Tensor:
        """The rows of a tensor over all Gaussians that this projection has."""
        return t if self.ids is None else t[self.ids]

    def packed(self) -> _Projected:
        """The visible Gaussians alone."""
        ids = self.visible.nonzero()[:, 0]
        parts = (t[ids] for t in (self.means2d, self.radii, self.depths, self.conics, self.opacities))
        return _Projected(*parts, visible=self.visible, ids=ids)


def _project(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    covars: Tensor | None,
    opacities: Tensor,
    viewmat: Tensor,
    K: Tensor,
    size: tuple[int, int],
    *,
    kernels: bool,
    antialiased: bool,
    near: float,
    far: float,
    eps2d: float,
    radius_clip: float,
) -> _Projected:
    if kernels and covars is None:
        radii, means2d, depths, conics = cuda.project(
            means, quats, scales, viewmat, K, *size, near=near, far=far, eps2d=eps2d, radius_clip=radius_clip
        )
        visible = (radii > 0).all(dim=-1)
        if antialiased:
            opacities = opacities * torch.where(visible, cuda.compensation(conics, eps2d), 1.0)
        return _Projected(means2d, radii, depths, conics, opacities, visible)
    # In PyTorch; the raster kernels take its 2D Gaussians too.
    covars = reference.covariance_3d(scales, quats) if covars is None else covars
    proj = reference.project_pinhole(means, covars, viewmat, K, *size, near=near, far=far, eps2d=eps2d)
    radii = torch.where(proj.radii > radius_clip, proj.radii, 0).to(torch.int32)[:, None].expand(-1, 2)
    if antialiased:
        opacities = opacities * proj.compensation
    depths = proj.depths.clamp_min(0.0) if kernels else proj.depths
    return _Projected(proj.means2d, radii, depths, proj.conics, opacities, radii[:, 0] > 0)


def _evaluate_sh(
    sh_degree: int,
    colors: Tensor | tuple[Tensor, Tensor],
    means: Tensor,
    viewmat: Tensor,
    visible: Tensor,
    *,
    kernels: bool,
) -> Tensor:
    """Per-Gaussian colours towards one camera as gsplat computes them: SH `+ 0.5`, clamped at zero."""
    parts = [t.to(means.dtype) for t in (colors if isinstance(colors, tuple) else (colors,))]  # half precision too
    if (stored := sum(t.shape[1] for t in parts)) < (needed := (sh_degree + 1) ** 2):
        msg = f"sh_degree={sh_degree} needs {needed} SH coefficients per Gaussian; colors has {stored}"
        raise ValueError(msg)
    if kernels:
        return cuda.view_colors(sh_degree, means, viewmat, parts[0], parts[1] if len(parts) > 1 else None, visible)
    cam_pos = -viewmat[:3, :3].T @ viewmat[:3, 3]
    return reference.sh_to_color(sh_degree, means - cam_pos, torch.cat(parts, dim=1))


def _rasterize(
    p: _Projected,
    means2d: Tensor,
    values: Tensor,
    background: Tensor | None,
    size: tuple[int, int],
    *,
    kernels: bool,
    absgrad: Tensor | None,
    tile_size: int,
) -> tuple[Tensor, Tensor]:
    """The per-Gaussian `values` `[N, D]` blended into one view `[H, W, D]`, and its alpha `[H, W, 1]`.

    `background` is that of the first channels; the others have none.
    """
    n_values = values.shape[1]
    if background is not None:
        background = torch.nn.functional.pad(background, (0, n_values - len(background)))
    if not kernels:
        ras = reference.rasterize(
            means2d, p.conics, values, p.opacities, p.depths, p.radii[:, 0].to(torch.int64), *size,
            tile_size=tile_size, absgrad=absgrad,
        )  # fmt: skip
        alpha = ras.alpha[..., None]
        return ras.image if background is None else ras.image + (1.0 - alpha) * background, alpha
    tiles = cuda.intersect(means2d, p.radii, p.depths, p.conics, p.opacities, *size)
    return cuda.rasterize(means2d, p.conics, values, p.opacities, tiles, *size, background=background, absgrad=absgrad)


def _stack(per_view: list[Tensor], leading: tuple[int, ...]) -> Tensor:
    return torch.stack(per_view).reshape(*leading, *per_view[0].shape)


def _join(per_view: list[Tensor], leading: tuple[int, ...], *, packed: bool) -> Tensor:
    """The per-Gaussian values of all views in gsplat's layout; those of a single view without a copy."""
    if packed:
        return torch.cat(per_view)
    return _stack(per_view, leading) if len(per_view) > 1 else per_view[0].reshape(*leading, *per_view[0].shape)


def _entries(projected: list[_Projected], leading: tuple[int, ...], *, packed: bool) -> dict[str, Any]:
    """The per-Gaussian entries of gsplat's `meta` except `means2d`."""
    radii = _join([p.radii for p in projected], leading, packed=packed)
    out: dict[str, Any] = {
        "radii": radii if _radii_per_axis() else radii.amax(dim=-1),
        "depths": _join([p.depths for p in projected], leading, packed=packed),
        "conics": _join([p.conics for p in projected], leading, packed=packed),
        "opacities": _join([p.opacities for p in projected], leading, packed=packed),
        "batch_ids": None,
        "camera_ids": None,
        "gaussian_ids": None,
    }
    if packed:
        ids = [p.ids for p in projected if p.ids is not None]
        out["batch_ids"] = torch.cat([torch.full_like(t, view // leading[-1]) for view, t in enumerate(ids)])
        out["camera_ids"] = torch.cat([torch.full_like(t, view % leading[-1]) for view, t in enumerate(ids)])
        out["gaussian_ids"] = torch.cat(ids)
    return out


def _radii_per_axis() -> bool:
    """Whether to report radii per image axis `[C, N, 2]` like gsplat from v1.5 on (one radius `[C, N]` before)."""
    try:
        major, minor = (int(x) for x in version("gsplat").split(".")[:2])
    except (PackageNotFoundError, ValueError):
        return True
    return (major, minor) >= (1, 5)


def rasterization(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    colors: Tensor | tuple[Tensor, Tensor] | None,
    viewmats: Tensor,
    Ks: Tensor,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    sh_degree: int | None = None,
    packed: bool = True,  # noqa: FBT001, FBT002 - gsplat's signature
    tile_size: int | None = None,
    backgrounds: Tensor | None = None,
    render_mode: Literal["RGB", "D", "ED", "RGB+D", "RGB+ED"] = "RGB",
    sparse_grad: bool = False,  # noqa: FBT001, FBT002
    absgrad: bool = False,  # noqa: FBT001, FBT002
    rasterize_mode: Literal["classic", "antialiased"] = "classic",
    *,
    covars: Tensor | None = None,
    extra_signals: Tensor | None = None,
    backend: str | None = None,
    **options: Any,  # noqa: ANN401 (gsplat's remaining keywords, checked against `_DEFAULTS`)
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Render `C` pinhole cameras; arguments and results as in `gsplat.rasterization`.

    `...` below are the dimensions of a batch of scenes, usually none; their views are rendered one after the other.

    Args:
        means: Centres `[..., N, 3]`.
        quats: Rotations `(w, x, y, z)` `[..., N, 4]`, normalised here.
        scales: Standard deviations `[..., N, 3]` (activated).
        opacities: Opacities in `[0, 1]` `[..., N]` (activated).
        colors: Values to blend `[..., N, D]` or per camera `[..., C, N, D]`, or SH coefficients `[N, K, D]` when
            `sh_degree` is given. The kernel tier blends all values, depth and extra signals included, in one pass of
            up to eight channels (more in further passes), and has SH for `D = 3` only. Other than in gsplat, the
            coefficients may also be a pair, the first row `[N, 1, D]` and the others `[N, K - 1, D]`: trainers that
            keep them as two parameters then need no `torch.cat`, which copies all of them in every step.
        viewmats: World-to-camera transforms `[..., C, 4, 4]`.
        Ks: Intrinsics `[..., C, 3, 3]`.
        width: Image width.
        height: Image height.
        near_plane: Near plane.
        far_plane: Far plane.
        radius_clip: Skip Gaussians whose screen radius is at most this many pixels.
        eps2d: Screen-space low-pass added to the 2D covariance.
        sh_degree: Evaluate `colors` as spherical harmonics up to this degree.
        packed: Report the per-Gaussian entries of `meta` for the visible Gaussians of all views in one row, as gsplat
            does by default. The images are the same; here `False` is the faster choice, as it saves the gathering.
        tile_size: Tile edge in pixels, by default 16; the kernel tier has 16 only.
        backgrounds: Colours `[..., C, D]` behind the Gaussians.
        render_mode: `"RGB"`, `"D"` (blended depth), `"ED"` (expected depth: blended depth over alpha) or one of
            the two depths after the colours as a last channel.
        sparse_grad: Not implemented.
        rasterize_mode: `"classic"`, or `"antialiased"` (the Mip-Splatting 2D filter).
        absgrad: After `backward()`, `meta["means2d"].absgrad` holds the summed absolute per-pixel gradients of the
            projected centres (the AbsGS densification signal). The kernel tier sums the absolute values of its
            passes per pixel, so with a loss on more than eight channels it can be a little larger than gsplat's
            absolute value of their sum.
        covars: Covariances `[..., N, 3, 3]`, used instead of `quats` and `scales`. They are projected in PyTorch.
        extra_signals: Further values to blend `[..., N, E]` or `[..., C, N, E]`, returned in
            `meta["render_extra_signals"]` `[..., C, H, W, E]`.
        backend: `"cuda"` (kernels) or `"reference"` (plain PyTorch); by default the kernels for tensors on a CUDA
            device and the reference tier otherwise.
        **options: The other keywords of gsplat, accepted with their gsplat defaults.

    Returns:
        `(render_colors [..., C, H, W, D, D + 1 or 1], render_alphas [..., C, H, W, 1], meta)`. As in gsplat,
        `meta["means2d"]` `[V, 2]` is the tensor the images are rendered from, so its `.grad` (after `retain_grad()`)
        is what gsplat's densification strategies read. `V` is the number of visible Gaussians summed over the views,
        which `batch_ids`, `camera_ids` and `gaussian_ids` `[V]` identify; with `packed=False` it is `..., C, N`, and
        those three are `None`. `radii` is `[V, 2]` int32, or `[V]` if the installed gsplat is older than v1.5 (its
        strategies expect that). Further keys: `depths`, `conics`, `opacities`, `width`, `height`, `tile_size`,
        `n_batches`, `n_cameras`; gsplat's tile lists are not among them.

    Raises:
        NotImplementedError: For an option outside of what is listed above.
    """
    tile_size = cuda.TILE_SIZE if tile_size is None else tile_size
    options["sparse_grad"] = sparse_grad
    if getattr(options.get("rolling_shutter"), "name", None) == "GLOBAL":
        del options["rolling_shutter"]  # gsplat's default, which means none
    modes = {"render_mode": render_mode, "rasterize_mode": rasterize_mode}
    kernels = _check(options, means, colors, tile_size, backend, sh_degree=sh_degree, **modes)
    size = (width, height)
    leading = viewmats.shape[:-2]  # [..., C]
    batch = (math.prod(means.shape[:-2]), leading[-1])
    cameras = _per_view(viewmats, 2, *batch)
    centres = _per_view(means, 2, *batch)
    projected = [
        _project(
            *gaussians, size, kernels=kernels, antialiased=rasterize_mode == "antialiased", near=near_plane,
            far=far_plane, eps2d=eps2d, radius_clip=radius_clip,
        )
        for gaussians in zip(
            centres, _per_view(quats, 2, *batch), _per_view(scales, 2, *batch), _per_view(covars, 3, *batch),
            _per_view(opacities, 1, *batch), cameras, _per_view(Ks, 2, *batch), strict=True,
        )
    ]  # fmt: skip
    if packed:
        projected = [p.packed() for p in projected]
    # One tensor for all views that each raster pass reads its slice from, so that gradients reach it.
    means2d = _join([p.means2d for p in projected], leading, packed=packed)

    def views(t: Tensor) -> Sequence[Tensor]:
        return t.split([len(p.means2d) for p in projected]) if packed else _per_view(t, 2, *batch)

    centres2d, buffers = views(means2d), []
    if absgrad:  # `backward()` fills it view by view; a hook on `means2d` that knows `means2d` would never be freed
        total = torch.zeros_like(means2d, requires_grad=False)
        means2d.absgrad, buffers = total, views(total)  # ty: ignore[unresolved-attribute]

    colored, depth = "RGB" in render_mode, render_mode.endswith("D")
    plain = colors if colored and sh_degree is None and isinstance(colors, torch.Tensor) else None  # not SH
    rgb = _per_view(plain, 2, *batch)
    signals = _per_view(extra_signals, 2, *batch)
    behind = _per_view(backgrounds if colored else None, 1, *batch)
    images, alphas = [], []
    for view, (p, centre) in enumerate(zip(projected, centres2d, strict=True)):
        base, signal = rgb[view], signals[view]
        if colored and colors is not None and sh_degree is not None:
            base = _evaluate_sh(sh_degree, colors, centres[view], cameras[view], p.visible, kernels=kernels)
        values = [] if base is None else [p.rows(base)]
        values += [p.depths[:, None]] if depth else []
        values += [] if signal is None else [p.rows(signal)]
        image, alpha = _rasterize(
            p, centre, torch.cat(values, dim=-1) if len(values) > 1 else values[0], behind[view], size,
            kernels=kernels, absgrad=buffers[view] if absgrad else None, tile_size=tile_size,
        )  # fmt: skip
        images.append(image)
        alphas.append(alpha)

    out, alpha = _stack(images, leading), _stack(alphas, leading)
    n_colors = out.shape[-1] - (0 if extra_signals is None else extra_signals.shape[-1])
    render_colors = out[..., :n_colors]
    if render_mode.endswith("ED"):
        expected = render_colors[..., -1:] / alpha.clamp_min(1e-10)
        render_colors = torch.cat([render_colors[..., :-1], expected], dim=-1)
    meta = _entries(projected, leading, packed=packed) | {
        "means2d": means2d,
        "width": width,
        "height": height,
        "tile_size": tile_size,
        "n_batches": batch[0],
        "n_cameras": batch[1],
    }
    if extra_signals is not None:
        meta["render_extra_signals"] = out[..., n_colors:]
    return render_colors, alpha, meta

"""The composable kernel tier: the stages of 3DGS rendering as autograd operations over CUDA kernels.

Each stage is one function (`project`, `spherical_harmonics`, `intersect`, `rasterize`); `render` chains them and
returns the same `RenderOutput` as the reference tier. Gradients flow through ordinary autograd, so losses, rules
and optimisers written against the reference tier work unchanged. The fused training step (one launch sequence for
forward, loss, backward and Adam) is a separate tier built on the same kernel library.

Limits of the kernels, raised as errors rather than worked around: one pinhole camera, float32, three colour
channels, tile size 16. The rasterizer blends up to eight channels in one pass: the colour, and depth and other values
next to it.

The kernels are in the libraries below `camelsplat/kernels` (`splat` is adapted from gsplat, Apache-2.0). Their argument
lists are read from the C prototypes in the sources, so the launch code cannot drift from them unnoticed.
"""

from __future__ import annotations

import contextlib
import functools
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import torch

from camelsplat import _kernels
from camelsplat.ops.reference import RenderOutput

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from torch import Tensor


TILE_SIZE = 16
SH_C0 = 0.2820947917738781
MAX_SH_DEGREE = 4
_CHANNELS = 3
RASTER_WIDTHS = (3, 4, 8)  # channels that a pass of the rasterizer can blend
_RASTER_FWD_THREADS = 64
_RASTER_FWD_SMEM = _RASTER_FWD_THREADS * (4 + 12 + 12 + 4)  # per thread: id, (xy, opacity), conic, patches
_RASTER_BWD_THREADS = 128

_ENTRY = re.compile(r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?(\w+)\s*\(([^{]*?)\)\s*\{')
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_SCALARS = {"int": "i", "long long": "l", "float": "f"}


def parse_prototypes(source: str) -> dict[str, tuple[tuple[str, str], ...]]:
    """The `extern "C"` kernels in `source`: name to parameters as `(C type, name)`, e.g. `("float*", "means")`."""
    out: dict[str, tuple[tuple[str, str], ...]] = {}
    for name, params in _ENTRY.findall(_COMMENT.sub("", source)):
        parsed = []
        for raw in params.split(","):
            words = raw.replace("*", " * ").split()
            ctype = " ".join(w for w in words[:-1] if w not in {"const", "__restrict__", "signed"})
            parsed.append((ctype.replace(" *", "*"), words[-1]))
        out[name] = tuple(parsed)
    return out


def _parsed(path: Path) -> dict[str, tuple[tuple[str, str], ...]]:
    return parse_prototypes(path.read_text(encoding="utf-8"))


@functools.cache
def libraries(root: Path = _kernels.KERNELS_DIR) -> dict[str, str]:
    """The kernel library (a folder below `root`) of every kernel."""
    return {name: path.parent.name for path in sorted(root.glob("*/*.cu")) for name in _parsed(path)}


@functools.cache
def prototypes(root: Path = _kernels.KERNELS_DIR) -> dict[str, tuple[tuple[str, str], ...]]:
    """Parameters of every kernel, parsed from the sources."""
    out: dict[str, tuple[tuple[str, str], ...]] = {}
    for path in sorted(root.glob("*/*.cu")):
        out.update(_parsed(path))
    return out


def signature(name: str) -> str:
    """Signature string of kernel `name` for the launcher: `p` pointer, `i` int32, `l` int64, `f` float.

    Raises:
        ValueError: A parameter has a type the launcher cannot pass.
    """
    letters = []
    for ctype, param in prototypes()[name]:
        if not ctype.endswith("*") and ctype not in _SCALARS:
            msg = f"kernel {name}: cannot pass parameter `{ctype} {param}`"
            raise ValueError(msg)
        letters.append("p" if ctype.endswith("*") else _SCALARS[ctype])
    return "".join(letters)


# Deterministic mode: the backward rasteriser sums in fixed point with this many fractional bits. Gradients are
# rounded to multiples of 2^-44 (6e-14; one pixel of a mean over a megapixel weighs 3e-7) and a per-Gaussian sum must
# stay below 2^19 in magnitude: background Gaussians hundreds of pixels wide reach 3e4 in the first steps.
DET_SCALE = 2.0**44
_deterministic = False


@contextlib.contextmanager
def deterministic(enabled: bool = True) -> Generator[None]:  # noqa: FBT001, FBT002
    """Inside the block, kernels with an order-dependent result run their deterministic variant.

    This concerns the backward rasteriser: thousands of pixels add to one Gaussian's gradient at once, and a
    float sum depends on the order in which they arrive. The deterministic variant sums integers (`DET_SCALE`),
    which makes two runs on the same device bit-identical, for a slower backward pass and 72 bytes more per
    Gaussian while it runs. Everything else in this module is deterministic as it is.

    The block also asks cuDNN for its deterministic algorithms: the composable tier's SSIM is a convolution, and
    cuDNN's default backward for it is not reproducible.
    """
    global _deterministic  # noqa: PLW0603
    before, _deterministic = _deterministic, enabled
    cudnn, torch.backends.cudnn.deterministic = (
        torch.backends.cudnn.deterministic,
        enabled or torch.backends.cudnn.deterministic,
    )
    try:
        yield
    finally:
        _deterministic = before
        torch.backends.cudnn.deterministic = cudnn


def is_deterministic() -> bool:
    """Whether a `deterministic()` block is active."""
    return _deterministic


def raster_width(channels: int) -> int:
    """The narrowest pass of the rasterizer that holds `channels`; the caller pads its values with zeros to it.

    Raises:
        ValueError: More channels than a pass can hold.
    """
    if channels > RASTER_WIDTHS[-1]:
        msg = f"a pass of the rasterizer blends at most {RASTER_WIDTHS[-1]} channels, got {channels}"
        raise ValueError(msg)
    return next(width for width in RASTER_WIDTHS if width >= channels)


def raster_backward(
    channels: int,
    absgrad: bool,  # noqa: FBT001
    n: int,
    device: torch.device,
    grid: int,
    head: tuple[Tensor | float | None, ...],
) -> Tensor:
    """Launch the backward rasteriser of `channels` channels with the arguments `head` (everything before the outputs).

    Returns the packed per-Gaussian gradients `[N, channels + 6]` float32, or `[N, channels + 8]` with `absgrad`:
    the channels, conic 3, mean2d 2, (absolute mean2d 2,) opacity 1.
    """
    stride = channels + (8 if absgrad else 6)
    det = _deterministic
    packed = torch.zeros((n, stride), dtype=torch.int64 if det else torch.float32, device=device)
    name = f"cs_raster_bwd_c{channels}_abs{int(absgrad)}"
    if det:
        launch(name + "_det", device, grid, _RASTER_BWD_THREADS, (*head, packed, DET_SCALE))
        return packed.to(torch.float64).mul_(1.0 / DET_SCALE).to(torch.float32)
    launch(name, device, grid, _RASTER_BWD_THREADS, (*head, packed))
    return packed


Ctx: TypeAlias = Any  # autograd's per-call context; it also carries our own attributes

_LOADED: dict[tuple[str, torch.device], _kernels.Kernel] = {}


def launch(
    name: str,
    device: torch.device,
    grid: int | tuple[int, int],
    threads: int | tuple[int, int],
    args: tuple[Tensor | float | None, ...],
    smem: int = 0,
) -> None:
    """Launch kernel `name` on `device` with `grid` blocks of `threads` threads (a number, or `(x, y)`)."""
    key = (name, device)
    kernel = _LOADED.get(key)
    if kernel is None:
        kernel = _LOADED[key] = _kernels.load_module(libraries()[name], device).function(name, signature(name))
    gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
    tx, ty = threads if isinstance(threads, tuple) else (threads, 1)
    _kernels.launch(kernel, (gx, gy, 1), (tx, ty, 1), args, smem)


def blocks(n: int, threads: int = 256) -> int:
    """Number of blocks of `threads` that cover `n` elements."""
    return (n + threads - 1) // threads


def _f32(name: str, t: Tensor, *shape: int) -> Tensor:
    """`t` as a contiguous tensor after checking dtype and trailing shape (`-1` matches any size)."""
    if t.dtype != torch.float32:
        msg = f"{name} must be float32 for the kernel tier, got {t.dtype}"
        raise TypeError(msg)
    if t.dim() != len(shape) or any(s not in (-1, d) for s, d in zip(shape, t.shape, strict=True)):
        msg = f"{name} must have shape {list(shape)} (-1: any), got {list(t.shape)}"
        raise ValueError(msg)
    return t.contiguous()


def bits_for_count(count: int) -> int:
    """Number of bits that hold the values `0 .. count - 1`."""
    return 0 if count <= 1 else (count - 1).bit_length()


# ---------------------------------------------------------------------------------------------- projection


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Ctx,
        means: Tensor,
        quats: Tensor,
        scales: Tensor,
        viewmat: Tensor,
        K: Tensor,
        width: int,
        height: int,
        eps2d: float,
        near: float,
        far: float,
        radius_clip: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        n = means.shape[0]
        radii = torch.empty((n, 2), dtype=torch.int32, device=means.device)
        means2d = means.new_empty((n, 2))
        depths = means.new_empty((n,))
        conics = means.new_empty((n, 3))
        if n:
            args = (n, means, quats, scales, viewmat, K, width, height, eps2d, near, far, radius_clip)
            launch("cs_projection_fwd", means.device, blocks(n), 256, (*args, radii, means2d, depths, conics))
        ctx.save_for_backward(means, quats, scales, viewmat, K, conics)
        ctx.radii = radii
        ctx.settings = (width, height, eps2d)
        ctx.mark_non_differentiable(radii)
        return radii, means2d, depths, conics

    @staticmethod
    def backward(  # ty: ignore[invalid-method-override]
        ctx: Ctx, _v_radii: Tensor | None, v_means2d: Tensor | None, v_depths: Tensor | None, v_conics: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        means, quats, scales, viewmat, K, conics = ctx.saved_tensors
        width, height, eps2d = ctx.settings
        n = means.shape[0]
        v_means2d = means.new_zeros((n, 2)) if v_means2d is None else v_means2d.contiguous()
        v_depths = means.new_zeros((n,)) if v_depths is None else v_depths.contiguous()
        v_conics = means.new_zeros((n, 3)) if v_conics is None else v_conics.contiguous()
        v_means, v_quats, v_scales = torch.zeros_like(means), torch.zeros_like(quats), torch.zeros_like(scales)
        v_viewmat = torch.zeros_like(viewmat) if ctx.needs_input_grad[3] else None
        if ctx.needs_input_grad[4]:
            msg = "the kernel tier has no gradient for the intrinsics K"
            raise NotImplementedError(msg)
        if n:
            args = (n, means, quats, scales, viewmat, K, width, height, eps2d, ctx.radii, conics)
            grads = (v_means2d, v_depths, v_conics, v_means, v_quats, v_scales, v_viewmat)
            launch("cs_projection_bwd", means.device, blocks(n), 256, (*args, *grads))
        return v_means, v_quats, v_scales, v_viewmat, None, None, None, None, None, None, None


def project(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    viewmat: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    near: float = 0.01,
    far: float = 1e10,
    eps2d: float = 0.3,
    radius_clip: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Project 3D Gaussians into a pinhole camera (EWA).

    Args:
        means: Centres `[N, 3]`.
        quats: Rotations `(w, x, y, z)` `[N, 4]`, normalised by the kernel.
        scales: Standard deviations `[N, 3]` (activated).
        viewmat: World-to-camera transform `[4, 4]`.
        K: Intrinsics `[3, 3]`.
        width: Image width.
        height: Image height.
        near: Near plane.
        far: Far plane.
        eps2d: Screen-space low-pass added to the 2D covariance.
        radius_clip: Gaussians with a pixel radius up to this are culled (`0`: none).

    Returns:
        `radii` `[N, 2]` int32 (per-axis pixel extent, `0` for culled Gaussians), `means2d` `[N, 2]`, `depths` `[N]`
        and `conics` `[N, 3]`.
    """
    return _Project.apply(
        _f32("means", means, -1, 3),
        _f32("quats", quats, -1, 4),
        _f32("scales", scales, -1, 3),
        _f32("viewmat", viewmat, 4, 4),
        _f32("K", K, 3, 3),
        width,
        height,
        eps2d,
        near,
        far,
        radius_clip,
    )


# ------------------------------------------------------------------------------------- spherical harmonics


class _SphericalHarmonics(torch.autograd.Function):
    """SH colours from `sh0` and `shN`, or from one tensor `sh0` with all coefficients (`shN` is `None`).

    One tensor is read and differentiated in place: taking it apart costs a copy of it and, backwards, three more
    tensors of its size. The kernels use `K` as the distance from one Gaussian to the next, so that they can start at
    its second row. The backward kernel also clears the rows after the ones it computes; the last of them is then the
    first row of the next Gaussian. So the first rows are written after it, and the buffer has one row more.
    At degree 0 the higher coefficients get zeros, not `None`: Adam would skip them and count its steps differently.
    """

    @staticmethod
    def forward(
        ctx: Ctx, means: Tensor, viewmat: Tensor, sh0: Tensor, shN: Tensor | None, mask: Tensor | None, degree: int
    ) -> Tensor:
        n = means.shape[0]
        colors = means.new_zeros((n, _CHANNELS))  # masked rows are left at zero
        if n and degree:
            higher, k = (sh0[:, 1:], sh0.shape[1]) if shN is None else (shN, shN.shape[1])
            args = (n, k, _CHANNELS, degree, means, viewmat, higher, mask, colors)
            launch("cs_sh_l1plus_fwd", means.device, blocks(n * _CHANNELS), 256, args)
        ctx.save_for_backward(means, viewmat, sh0, shN)
        ctx.mask, ctx.degree = mask, degree
        return colors.add_(sh0[:, 0], alpha=SH_C0)

    @staticmethod
    def backward(ctx: Ctx, v_colors: Tensor) -> tuple[Tensor | None, ...]:  # ty: ignore[invalid-method-override]
        means, viewmat, sh0, shN = ctx.saved_tensors
        n, extra = means.shape[0], int(shN is None)
        higher, k = (sh0[:, 1:], sh0.shape[1]) if shN is None else (shN, shN.shape[1])
        v_first, v_means, v_viewmat, rows = v_colors * SH_C0, None, None, None
        if n and ctx.degree:
            rows = means.new_empty((n * k + extra, _CHANNELS))
            v_means = torch.zeros_like(means) if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] else None
            args = (n, k, _CHANNELS, means, viewmat, higher, ctx.mask, v_colors.contiguous())
            outs = (rows[extra:], v_means, None)
            launch(f"cs_sh_l1plus_bwd_d{ctx.degree}", means.device, blocks(n * _CHANNELS), 256, (*args, *outs))
        if ctx.needs_input_grad[1] and v_means is not None:  # through the camera centre -R^T t, which every mean sees
            total = v_means.sum(dim=0)
            v_viewmat = torch.zeros_like(viewmat)
            v_viewmat[:3, :3] = torch.outer(viewmat[:3, 3], total)
            v_viewmat[:3, 3] = viewmat[:3, :3] @ total
        if shN is not None:
            v_shN = torch.zeros_like(shN) if rows is None else rows.view(n, k, _CHANNELS)
            return v_means, v_viewmat, v_first[:, None], v_shN, None, None
        v_sh = torch.zeros_like(sh0) if rows is None else rows[: n * k].view(n, k, _CHANNELS)
        v_sh[:, 0] = v_first
        return v_means, v_viewmat, v_sh, None, None, None


def spherical_harmonics(
    degree: int, means: Tensor, viewmat: Tensor, sh0: Tensor, shN: Tensor | None, *, mask: Tensor | None = None
) -> Tensor:
    """Evaluate SH colours `[N, 3]` towards one camera: the plain sum, without the `+ 0.5` shift or a clamp.

    Args:
        degree: Active SH degree, `0..4`; coefficient rows above it are ignored.
        means: Centres `[N, 3]`.
        viewmat: World-to-camera transform `[4, 4]`.
        sh0: Degree-0 coefficients `[N, 1, 3]`, or all coefficients `[N, K, 3]` if `shN` is `None`.
        shN: Coefficients of degree 1 and above `[N, K, 3]`.
        mask: Optional bool `[N]`; the higher-degree part is evaluated only where it is set (elsewhere the colour
            is the degree-0 term alone).
    """
    sh0 = _f32("sh0", sh0, -1, -1 if shN is None else 1, _CHANNELS)
    shN = None if shN is None else _f32("shN", shN, -1, -1, _CHANNELS)
    degree = min(degree, round((sh0.shape[1] + (0 if shN is None else shN.shape[1])) ** 0.5) - 1)
    if not 0 <= degree <= MAX_SH_DEGREE:
        msg = f"SH degree must be in 0..{MAX_SH_DEGREE}, got {degree}"
        raise ValueError(msg)
    if mask is not None:
        mask = mask.to(torch.bool).contiguous()
    means, viewmat = _f32("means", means, -1, 3), _f32("viewmat", viewmat, 4, 4)
    return _SphericalHarmonics.apply(means, viewmat, sh0, shN, mask, degree)


# ---------------------------------------------------------------------------------------- tile intersection


@dataclass(frozen=True)
class Tiles:
    """The depth-sorted Gaussian list of every tile.

    Attributes:
        offsets: Start of each tile's list in `flatten_ids` `[tile_height * tile_width]`, int64.
        flatten_ids: Gaussian indices, tile after tile, each tile front to back `[n_isects]`, int32.
        width: Number of tile columns.
        height: Number of tile rows.
    """

    offsets: Tensor
    flatten_ids: Tensor
    width: int
    height: int


@torch.no_grad()
def intersect(
    means2d: Tensor,
    radii: Tensor,
    depths: Tensor,
    conics: Tensor | None,
    opacities: Tensor | None,
    width: int,
    height: int,
    *,
    stable: bool = True,
) -> Tiles:
    """List, per 16-pixel tile, the Gaussians that touch it, front to back (exact tile test from the conic).

    Args:
        means2d: Projected centres `[N, 2]`.
        radii: Pixel extents `[N, 2]` int32 from `project`.
        depths: Camera depths `[N]`, non-negative.
        conics: Inverse 2D covariances `[N, 3]`; `None` (with `opacities`) lists every tile of the box
            `means2d ± radii` instead.
        opacities: Opacities `[N]`; they bound each Gaussian's footprint.
        width: Image width.
        height: Image height.
        stable: Keep Gaussians of equal depth in index order, which makes the render reproducible.
    """
    means2d, depths = _f32("means2d", means2d, -1, 2), _f32("depths", depths, -1)
    if conics is not None and opacities is not None:
        conics, opacities = _f32("conics", conics, -1, 3), _f32("opacities", opacities, -1)
    else:
        conics = opacities = None
    if radii.dtype != torch.int32 or radii.shape != (means2d.shape[0], 2):
        msg = f"radii must be int32 [N, 2] as returned by `project`, got {radii.dtype} {list(radii.shape)}"
        raise TypeError(msg)
    radii = radii.contiguous()
    device, n = means2d.device, means2d.shape[0]
    tile_w, tile_h = -(-int(width) // TILE_SIZE), -(-int(height) // TILE_SIZE)  # they may be numpy's integers
    n_tiles = tile_w * tile_h
    bits = bits_for_count(n_tiles)
    offsets = torch.zeros(n_tiles, dtype=torch.int64, device=device)
    flatten_ids = torch.empty(0, dtype=torch.int32, device=device)
    if n == 0:
        return Tiles(offsets, flatten_ids, tile_w, tile_h)

    counts = torch.zeros(n, dtype=torch.int32, device=device)
    common = (n, means2d, radii, depths, conics, opacities)
    grid = (TILE_SIZE, tile_w, tile_h, bits, 0, 0, n_tiles)
    launch("cs_intersect_count", device, blocks(n), 256, (*common, *grid, counts))
    flatten_ids = tile_lists(common, counts, tile_w, tile_h, offsets, stable=stable)
    return Tiles(offsets, flatten_ids, tile_w, tile_h)


def tile_lists(
    common: tuple[int, Tensor, Tensor, Tensor, Tensor | None, Tensor | None],
    counts: Tensor,
    tile_w: int,
    tile_h: int,
    offsets: Tensor,
    *,
    stable: bool = True,
    after_sync: Callable[[], object] | None = None,
) -> Tensor:
    """Sort the tile intersections: per tile front to back. Fills `offsets`, returns `flatten_ids`.

    `common` is `(N, means2d, radii, depths, conics, opacities)` and `counts` the tiles each Gaussian touches. Only
    the Gaussians that touch a tile are laid out (late in training about a third of them), front to back first (a
    sort of their depths), so the intersections then need a stable sort by tile id alone, 16 bits, instead of one by
    the 64-bit (tile, depth) key: the same order, at about a third of the cost. Ties in depth keep index order when
    `stable`, as the 64-bit sort did.

    The host reads two sizes: the number of visible Gaussians (inside `nonzero`) and, after their depth sort, the
    number of intersections. That costs less than reducing `counts` twice over all N to read both at once.
    `after_sync` is called right after the second: work launched there (a large kernel that does not need the lists)
    keeps the GPU busy while the host queues the small kernels of the tile sort.
    """
    depths = common[3]
    device, n_tiles = counts.device, tile_w * tile_h
    visible = torch.nonzero(counts).squeeze(1)  # reads its size on the host
    n_visible = visible.shape[0]
    by_depth = visible[torch.sort(depths[visible], stable=stable).indices]
    sorted_counts = counts[by_depth]
    ends = torch.cumsum(sorted_counts, dim=0, dtype=torch.int64)
    starts = ends - sorted_counts
    n_isects = int(ends[-1]) if n_visible else 0
    if after_sync is not None:
        after_sync()
    if n_isects == 0:
        offsets.zero_()
        return torch.empty(0, dtype=torch.int32, device=device)
    small = n_tiles <= torch.iinfo(torch.int16).max
    tile_ids = torch.empty(n_isects, dtype=torch.int16 if small else torch.int32, device=device)
    flatten_ids = torch.empty(n_isects, dtype=torch.int32, device=device)
    means2d, radii, _, conics, opacities = common[1:]
    args = (
        n_visible,
        means2d,
        radii,
        conics,
        opacities,
        by_depth,
        starts,
        TILE_SIZE,
        tile_w,
        tile_h,
        tile_ids,
        flatten_ids,
    )
    kernel = "cs_intersect_emit_tiles_i16" if small else "cs_intersect_emit_tiles_i32"
    launch(kernel, device, blocks(n_visible), 256, args)
    tile_ids, order = torch.sort(tile_ids, stable=True)  # stable: keeps the depth order inside each tile
    first = torch.arange(n_tiles, dtype=tile_ids.dtype, device=device)
    offsets.copy_(torch.searchsorted(tile_ids, first))
    return flatten_ids[order]


# -------------------------------------------------------------------------------------------- rasterisation


class _Rasterize(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Ctx,
        means2d: Tensor,
        conics: Tensor,
        colors: Tensor,
        opacities: Tensor,
        background: Tensor | None,
        offsets: Tensor,
        flatten_ids: Tensor,
        absgrad: Tensor | None,
        width: int,
        height: int,
        tile_w: int,
        tile_h: int,
    ) -> tuple[Tensor, Tensor]:
        n, n_isects, channels = means2d.shape[0], flatten_ids.shape[0], colors.shape[1]
        image = means2d.new_empty((height, width, channels))
        alpha = means2d.new_empty((height, width, 1))
        last_ids = torch.empty((height, width), dtype=torch.int32, device=means2d.device)
        scene = (means2d, conics, colors, opacities, background, None, width, height, tile_w, tile_h)
        args = (n, n_isects, *scene, offsets, flatten_ids, image, alpha, last_ids)
        name = f"cs_raster_fwd_c{channels}_t16"
        launch(name, means2d.device, tile_w * tile_h, _RASTER_FWD_THREADS, args, _RASTER_FWD_SMEM)
        ctx.save_for_backward(means2d, conics, colors, opacities, background, alpha)
        ctx.lists = (offsets, flatten_ids, last_ids, absgrad)
        ctx.size = (width, height, tile_w, tile_h)
        ctx.deterministic = _deterministic  # the caller of `backward()` may be outside of the block
        return image, alpha

    @staticmethod
    def backward(  # ty: ignore[invalid-method-override]
        ctx: Ctx, v_image: Tensor | None, v_alpha: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        means2d, conics, colors, opacities, background, alpha = ctx.saved_tensors
        offsets, flatten_ids, last_ids, absgrad = ctx.lists
        width, height, tile_w, tile_h = ctx.size
        n, n_isects, c = means2d.shape[0], flatten_ids.shape[0], colors.shape[1]
        v_image = alpha.new_zeros((height, width, c)) if v_image is None else v_image.contiguous()
        v_alpha = torch.zeros_like(alpha) if v_alpha is None else v_alpha.contiguous()
        if n_isects:
            scene = (means2d, conics, colors, opacities, background, None, width, height, tile_w, tile_h)
            state = (offsets, flatten_ids, alpha, last_ids, v_image, v_alpha)
            head = (n_isects, *scene, *state)
            with deterministic(ctx.deterministic):
                packed = raster_backward(c, absgrad is not None, n, means2d.device, tile_w * tile_h, head)
        else:
            packed = means2d.new_zeros((n, c + (8 if absgrad is not None else 6)))
        v_colors, v_conics = packed[:, :c].contiguous(), packed[:, c : c + 3].contiguous()
        v_means2d, v_opacities = packed[:, c + 3 : c + 5].contiguous(), packed[:, -1].contiguous()
        if absgrad is not None:
            absgrad.add_(packed[:, c + 5 : c + 7])
        v_background = None
        if background is not None and ctx.needs_input_grad[4]:
            v_background = (v_image * (1.0 - alpha)).sum(dim=(0, 1))
        return v_means2d, v_conics, v_colors, v_opacities, v_background, None, None, None, None, None, None, None


def rasterize(
    means2d: Tensor,
    conics: Tensor,
    colors: Tensor,
    opacities: Tensor,
    tiles: Tiles,
    width: int,
    height: int,
    *,
    background: Tensor | None = None,
    absgrad: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Composite the Gaussians front to back into an image.

    Args:
        means2d: Projected centres `[N, 2]`.
        conics: Inverse 2D covariances `[N, 3]`.
        colors: Colours, or any other values to blend `[N, C]`; up to eight channels take one pass.
        opacities: Opacities `[N]`.
        tiles: The per-tile lists from `intersect`.
        width: Image width.
        height: Image height.
        background: Values `[C]` composited behind the Gaussians.
        absgrad: Optional buffer `[N, 2]`. Each `backward()` adds the per-pixel absolute gradient of `means2d` to
            it (the AbsGS densification signal); it is an output, not part of the graph. With more than eight
            channels the absolute values are taken pass by pass.

    Returns:
        The image `[H, W, C]` and the accumulated opacity `[H, W, 1]`.
    """
    n, channels = means2d.shape[0], colors.shape[-1]
    means2d, conics = _f32("means2d", means2d, -1, 2), _f32("conics", conics, n, 3)
    colors, opacities = _f32("colors", colors, n, channels), _f32("opacities", opacities, n)
    if background is not None:
        background = _f32("background", background, channels)
    if absgrad is not None and (absgrad.shape != (n, 2) or absgrad.dtype != torch.float32 or absgrad.requires_grad):
        msg = f"absgrad must be a float32 buffer of shape [{n}, 2] that does not require grad"
        raise ValueError(msg)
    lists = (tiles.offsets, tiles.flatten_ids, absgrad, width, height, tiles.width, tiles.height)
    images, alphas = [], []
    for at in range(0, channels, RASTER_WIDTHS[-1]):
        part = colors[:, at : at + RASTER_WIDTHS[-1]].contiguous()
        behind = None if background is None else background[at : at + RASTER_WIDTHS[-1]]
        count = part.shape[1]
        padding = (0, raster_width(count) - count)
        if padding[1]:
            part = torch.nn.functional.pad(part, padding)
            behind = None if behind is None else torch.nn.functional.pad(behind, padding)
        image, alpha = _Rasterize.apply(means2d, conics, part, opacities, behind, *lists)
        images.append(image[..., :count] if padding[1] else image)
        alphas.append(alpha)
    return images[0] if len(images) == 1 else torch.cat(images, dim=-1), alphas[0]


# ----------------------------------------------------------------------------------------------------- loss


class _L1Ssim(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Ctx, image: Tensor, target: Tensor, ssim_weight: float) -> Tensor:
        height, width = image.shape[:2]
        # Three maps between the two kernels, and the gradient, which is computed along with the value.
        scratch = image.new_empty((4, *image.shape))
        sums = image.new_zeros(2)  # [sum of SSIM, sum of |image - target|], accumulated by the kernel
        grid, threads = (blocks(width, 16), blocks(height, 16)), (16, 16)
        count = float(height * width * _CHANNELS)
        head = (height, width, _CHANNELS, 0.01**2, 0.03**2, image, target, scratch[0], scratch[1], scratch[2])
        launch("cs_ssim_l1_fwd", image.device, grid, threads, (*head, 1, sums, 0))
        tail = (scratch[3], 1, -ssim_weight, count, 0, 1.0 - ssim_weight, count)
        launch("cs_ssim_l1_bwd", image.device, grid, threads, (*head, *tail))
        ctx.save_for_backward(scratch[3])
        return (1.0 - ssim_weight) * sums[1] / count + ssim_weight * (1.0 - sums[0] / count)

    @staticmethod
    def backward(ctx: Ctx, v: Tensor) -> tuple[Tensor, None, None]:  # ty: ignore[invalid-method-override]
        (grad,) = ctx.saved_tensors
        return v * grad, None, None


def l1_ssim(image: Tensor, target: Tensor, ssim_weight: float = 0.2) -> Tensor:
    """The 3DGS photometric loss in two kernels, differentiable in `image`; 0-dim, on the device.

    `(1 - ssim_weight) * mean|image - target| + ssim_weight * (1 - SSIM)` of two `[H, W, 3]` float32 images, with the
    SSIM of `camelsplat.eval.metrics.ssim` (window 11, sigma 1.5, zero padding, mean over all pixels and channels).
    """
    image = _f32("image", image, -1, -1, _CHANNELS)
    return _L1Ssim.apply(image, _f32("target", target, *image.shape), ssim_weight)


# --------------------------------------------------------------------------------------------------- render


_MIN_COMPENSATION = 0.005  # as in the kernels (common.h)


def view_colors(
    sh_degree: int | None, means: Tensor, viewmat: Tensor, sh0: Tensor, shN: Tensor | None, mask: Tensor
) -> Tensor:
    """Per-Gaussian colours `[N, 3]` towards one camera, `max(SH + 0.5, 0)`; `sh0` itself without a degree."""
    if sh_degree is None:
        return _f32("sh0", sh0, -1, 1, _CHANNELS)[:, 0].contiguous()
    return (spherical_harmonics(sh_degree, means, viewmat, sh0, shN, mask=mask) + 0.5).clamp_min(0.0)


def compensation(conics: Tensor, eps2d: float) -> Tensor:
    """The anti-aliasing opacity factor `sqrt(det(cov2d) / det(cov2d + eps2d I))` `[N]`, from the conics `[N, 3]`.

    The projection kernel returns the inverse `C` of the blurred covariance `S + eI` only, and with it the factor is
    `sqrt(det(I - e C)) = sqrt(1 - e tr(C) + e^2 det(C))`. Nothing is divided by `det(C)`, which is close to 0 for a
    Gaussian right in front of the camera: the gradient of that overflows.
    """
    a, b, c = conics.unbind(-1)
    return (1.0 - eps2d * (a + c) + eps2d**2 * (a * c - b * b)).clamp(_MIN_COMPENSATION**2, 1.0).sqrt()


def render(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    sh0: Tensor,
    shN: Tensor | None,
    viewmat: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    sh_degree: int | None = 3,
    background: Tensor | None = None,
    near: float = 0.01,
    far: float = 1e10,
    eps2d: float = 0.3,
    antialiased: bool = False,
    absgrad: bool = False,
    depth: bool = False,
    extras: dict[str, Tensor] | None = None,
    shift: Tensor | None = None,
) -> RenderOutput:
    """Render 3D Gaussians into one pinhole camera with the CUDA kernels.

    Arguments as in `camelsplat.ops.reference.render`, with the SH coefficients split into `sh0` `[N, 1, 3]` and
    `shN` `[N, K, 3]`; with `shN=None`, `sh0` holds all of them `[N, K, 3]`. With `sh_degree=None`, `sh0` holds the
    colours as they are blended and `shN` is not read.

    `depth` and `extras` are blended in the same pass as the colour as long as they fit (`RASTER_WIDTHS`: depth and
    four more channels), the rest in further passes. With `absgrad` the statistic counts the loss terms on everything
    that is blended, as in the reference tier. The output's `max_weight` and `contribution` are `None`: the kernels do
    not produce them. A Gaussian's
    footprint is cut where its alpha falls below 1/255 (exact tile test), not at three standard deviations as in the
    reference tier, so the two tiers agree closely but not bit for bit.

    Raises:
        NotImplementedError: `K` requires a gradient: the kernels have none for it.
    """
    learned = K.requires_grad and torch.is_grad_enabled()
    if learned:
        msg = 'the kernels have no gradient for K (focal length and centre): use backend="reference", or a fixed K'
        raise NotImplementedError(msg)
    radii, means2d, depths, conics = project(
        means, quats, scales, viewmat, K.detach(), width, height, near=near, far=far, eps2d=eps2d
    )
    visible = (radii > 0).all(dim=-1)
    if shift is not None:
        means2d = means2d + shift
    colors = view_colors(sh_degree, means, viewmat, sh0, shN, visible)
    if antialiased:
        opacities = opacities * torch.where(visible, compensation(conics, eps2d), 1.0)
    tiles = intersect(means2d, radii, depths, conics, opacities, width, height)
    if means2d.requires_grad:
        means2d.retain_grad()
    n_all = means.shape[0]
    means2d_abs = torch.zeros_like(means2d, requires_grad=False) if absgrad else None
    names = list(extras or {})
    values = [colors, *([depths[:, None]] if depth else [])]
    values += [_f32(name, (extras or {})[name], n_all, -1) for name in names]
    packed = torch.cat(values, dim=-1) if len(values) > 1 else colors
    if background is not None and len(values) > 1:
        background = torch.nn.functional.pad(
            _f32("background", background, _CHANNELS), (0, packed.shape[1] - _CHANNELS)
        )
    channels, alpha = rasterize(
        means2d, conics, packed, opacities, tiles, width, height, background=background, absgrad=means2d_abs
    )
    parts = list(channels.split([v.shape[1] for v in values], dim=-1)) if len(values) > 1 else [channels]
    return RenderOutput(
        image=parts[0],
        alpha=alpha[..., 0],
        depth=parts[1][..., 0] if depth else None,
        extras=dict(zip(names, parts[2 if depth else 1 :], strict=True)),
        means2d=means2d,
        radii=radii.amax(dim=-1).to(torch.int64),
        depths=depths,
        max_weight=None,
        contribution=None,
        means2d_abs=means2d_abs,
    )

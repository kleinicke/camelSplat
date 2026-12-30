"""Render a `Gaussians` set into a camera, through a named backend.

A backend is a function with the signature of `render_reference`. All of them return the same `RenderOutput`, so
training, rules and evaluation do not depend on the tier.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple, Protocol

import torch

from camelsplat._kernels import load_module, no_cuda_reason
from camelsplat.ops import cuda, reference

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from camelsplat.data.view import View
    from camelsplat.ops.reference import RenderOutput
    from camelsplat.scene.gaussians import Gaussians

log = logging.getLogger(__name__)


class Splats(NamedTuple):
    """What a backend draws: the values of a `Gaussians` set as they are rendered, or a caller's own."""

    means: Tensor
    quats: Tensor
    scales: Tensor
    opacities: Tensor
    sh0: Tensor  # with `sh_degree=None`: the colours as they are blended
    shN: Tensor  # noqa: N815 - the name everywhere


class Backend(Protocol):
    """Signature of a render backend."""

    def __call__(
        self,
        splats: Splats,
        view: View,
        *,
        sh_degree: int | None,
        background: Tensor | None,
        extras: dict[str, Tensor] | None,
        depth: bool,
        absgrad: bool,
        antialiased: bool,
    ) -> RenderOutput:
        """Render one view."""
        ...


MIP_EPS2D = 0.1  # Mip-Splatting's screen-space filter variance (Yu et al. 2024, sections 5.2 and 6.1)


def filtered(scales: Tensor, opacities: Tensor, size: Tensor | None) -> tuple[Tensor, Tensor]:
    """Scales `[N, 3]` and opacities `[N]` as rendered with the 3D smoothing filter of standard deviation `size` `[N]`.

    Mip-Splatting (Yu et al. 2024, eq. 9): with the filter's standard deviation `f` per Gaussian, the covariance
    becomes `S + f^2 I` and the opacity is scaled by `sqrt(det(S) / det(S + f^2 I))`.
    """
    if size is None:
        return scales, opacities
    blurred = (scales * scales + (size * size)[:, None]).sqrt()
    return blurred, opacities * (scales / blurred).prod(dim=-1)  # the root of a product has no finite gradient at 0


def render_reference(
    splats: Splats,
    view: View,
    *,
    sh_degree: int | None,
    background: Tensor | None,
    extras: dict[str, Tensor] | None = None,
    depth: bool = True,  # noqa: ARG001 - this tier always renders depth
    absgrad: bool = False,
    antialiased: bool = False,
) -> RenderOutput:
    """The reference tier: autograd through plain PyTorch, any device."""
    means, quats, scales, opacities, sh0, shN = splats
    degree = (
        None if sh_degree is None else min(sh_degree, reference.MAX_SH_DEGREE, round((1 + shN.shape[1]) ** 0.5) - 1)
    )
    colors = sh0[:, 0] if degree is None else sh0 if degree == 0 else torch.cat([sh0, shN], dim=1)
    camera = (view.viewmat, view.K, view.width, view.height)
    return reference.render(
        means,
        quats,
        scales,
        opacities,
        colors,
        *camera,
        sh_degree=degree,
        background=background,
        extras=extras,
        absgrad=absgrad,
        antialiased=antialiased,
        eps2d=MIP_EPS2D if antialiased else reference.EPS2D,
    )


def render_cuda(
    splats: Splats,
    view: View,
    *,
    sh_degree: int | None,
    background: Tensor | None,
    extras: dict[str, Tensor] | None = None,
    depth: bool = False,
    absgrad: bool = False,
    antialiased: bool = False,
) -> RenderOutput:
    """The composable kernel tier: autograd over CUDA kernels (`camelsplat.ops.cuda`), CUDA devices only."""
    camera = (view.viewmat, view.K, view.width, view.height)
    return cuda.render(
        *splats,
        *camera,
        sh_degree=sh_degree,
        background=background,
        depth=depth,
        extras=extras,
        absgrad=absgrad,
        antialiased=antialiased,
        eps2d=MIP_EPS2D if antialiased else reference.EPS2D,
    )


# "fused" names a training tier (`camelsplat.train.fused`); a render outside of a training step uses the same kernels.
BACKENDS: dict[str, Backend] = {"reference": render_reference, "cuda": render_cuda, "fused": render_cuda}


def resolve_device(device: torch.device | str = "auto") -> torch.device:
    """`"auto"` as CUDA if PyTorch sees a GPU, else the CPU; any other device as it is.

    Raises:
        ValueError: The device is a GPU other than PyTorch's current one, where the kernels would not run.
    """
    if str(device) != "auto":
        given = torch.device(device)
        if given.index is not None and torch.cuda.is_available() and given.index != torch.cuda.current_device():
            msg = f"only the current GPU can be used: choose this one with CUDA_VISIBLE_DEVICES={given.index}"
            raise ValueError(msg)
        return given
    if torch.cuda.is_available():
        return torch.device("cuda")
    _say(logging.WARNING, f"on the CPU, for tests and very small scenes: {no_cuda_reason()}")
    return torch.device("cpu")


def resolve_backend(backend: str, device: torch.device, *, fused: bool = False) -> str:
    """The tier `"auto"` stands for on `device`: the kernels on a GPU, the reference tier elsewhere.

    Args:
        backend: `"auto"`, or a key of `BACKENDS`, which is only checked.
        device: Where the Gaussians are.
        fused: Whether this is a training run that the fused tier can do.

    Raises:
        KernelUnavailableError: The device is a GPU but the kernels do not load. There is no quiet way down to the
            slow tier.
    """
    if backend == "auto":
        backend = "reference" if device.type != "cuda" else "fused" if fused else "cuda"
    if backend not in BACKENDS:
        msg = f"unknown backend {backend!r}; available: {sorted(BACKENDS)}"
        raise ValueError(msg)
    if device.type == "cuda" and backend != "reference":
        load_module("splat", device)
    _say(logging.INFO, f"{backend} tier on {device}")
    return backend


@functools.cache
def _say(level: int, text: str) -> None:
    """Log `text` the first time."""
    log.log(level, text)


def render(
    gaussians: Gaussians,
    view: View,
    *,
    depth: bool = False,
    extras: dict[str, Tensor] | None = None,
    means: Tensor | None = None,
    quats: Tensor | None = None,
    scales: Tensor | None = None,
    opacities: Tensor | None = None,
    colors: Tensor | None = None,
    sh_degree: int | None = None,
    background: Tensor | Sequence[float] | None = None,
    antialiased: bool = False,
    absgrad: bool = False,
    backend: str = "auto",
) -> RenderOutput:
    """Render one view, differentiable.

    `means` to `colors` replace what the set holds, for scenes that move, are lit or are decoded by a network. They
    have the units of `Gaussians.get`; if all five are given, their number may be another than the set's.

    A set trained with the 3D filter of Mip-Splatting (its buffer `filter3d` `[N]`) is rendered with it.

    Args:
        gaussians: The scene.
        view: The camera.
        depth: Also render the blended depth (`RenderOutput.depth`, otherwise `None`).
        extras: Named per-Gaussian values `[N, E]` blended like the colour and returned in `RenderOutput.extras`. The
            kernels blend eight channels in one pass, the colour, depth and extras together.
        means: Centres `[N, 3]`.
        quats: Rotations `[N, 4]`, w first; they need not be normalised.
        scales: Standard deviations along the three axes `[N, 3]`.
        opacities: Opacities in `[0, 1]` `[N]`.
        colors: Colours `[N, 3]` as they are blended, instead of the spherical harmonics.
        sh_degree: Highest SH degree to evaluate; all stored degrees if omitted.
        background: Colour `[3]` behind the Gaussians.
        antialiased: The Mip-Splatting 2D filter: a screen-space low-pass of 0.1 px^2 instead of 0.3, with the
            opacity scaled so that a Gaussian smaller than a pixel gets fainter instead of staying a pixel wide.
        absgrad: Collect the per-pixel absolute gradient of the projected centres on `backward()`
            (`RenderOutput.means2d_abs`), the AbsGS densification signal.
        backend: Key in `BACKENDS`; `"auto"` is the kernels for Gaussians on a CUDA device, else the reference tier.
    """
    params, size = gaussians.params, gaussians.buffers.get("filter3d")
    partly = any(x is None for x in (means, quats, scales, opacities, colors))
    if size is not None and not (scales is None and opacities is None):
        msg = "this set has the 3D filter of Mip-Splatting, which acts on its own scales and opacities: give neither"
        raise ValueError(msg)
    if scales is None or opacities is None:
        stored = filtered(gaussians.get("scales"), gaussians.get("opacities"), size)
        scales, opacities = stored[0] if scales is None else scales, stored[1] if opacities is None else opacities
    splats = Splats(
        params["means"] if means is None else means,
        params["quats"] if quats is None else quats,
        scales,
        opacities,
        *((params["sh0"], params["shN"]) if colors is None else (colors[:, None], colors[:, None])),
    )
    counts = [len(x) for x in splats[:5]]
    if len({*counts, *([len(gaussians)] if partly else [])}) > 1:
        msg = f"{len(gaussians)} Gaussians, but {counts} means, quats, scales, opacities and colours are to be rendered"
        raise ValueError(msg + "; another number than the set's needs all five")
    for name, value, want in (("opacities", opacities, 1), *((name, x, 2) for name, x in (extras or {}).items())):
        if value.dim() != want or len(value) != len(splats.means):
            shape = f"[{len(splats.means)}{', E' * (want - 1)}]"
            msg = f"{name} have to be {shape}, one row per Gaussian, got {list(value.shape)}"
            raise ValueError(msg)
    if background is not None:
        background = torch.as_tensor(background).to(splats.means)
    view = replace(view, viewmat=view.viewmat.to(splats.means), K=view.K.to(splats.means))
    out = BACKENDS[resolve_backend(backend, splats.means.device)](
        splats,
        view,
        sh_degree=None if colors is not None else cuda.MAX_SH_DEGREE if sh_degree is None else sh_degree,
        background=background,
        extras=extras,
        depth=depth,
        absgrad=absgrad,
        antialiased=antialiased,
    )
    return out if depth else replace(out, depth=None)

"""The loss between a render and its photo."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from camelsplat import _kernels
from camelsplat.eval import metrics
from camelsplat.ops import cuda

if TYPE_CHECKING:
    from torch import Tensor


@functools.cache
def _loads(device: torch.device) -> bool:
    try:
        _kernels.load_module("splat", device)
    except _kernels.KernelUnavailableError:
        return False
    return True


def on_kernels(image: Tensor) -> bool:
    """Whether the kernels can take the loss of this image."""
    return image.is_cuda and image.dtype == torch.float32 and _loads(image.device)


def image_loss(image: Tensor, target: Tensor | None, *, ssim: float = 0.2) -> Tensor:
    """The loss of 3DGS: `(1 - ssim) * L1 + ssim * (1 - SSIM)` (Kerbl et al. 2023, eq. 7).

    Args:
        image: The render `[H, W, 3]`.
        target: The photo `[H, W, 3]` in `[0, 1]`, as `View.image` holds it.
        ssim: Weight of the structural part.
    """
    if target is None or image.shape != target.shape:
        got = "none" if target is None else f"one of shape {list(target.shape)}"
        msg = f"image_loss compares a render of shape {list(image.shape)} with a photo of the same shape, got {got}"
        raise ValueError(msg)
    if on_kernels(image) and not target.requires_grad:  # the kernel has no gradient for the photo
        return cuda.l1_ssim(image, target, ssim)
    loss = (1.0 - ssim) * (image - target).abs().mean()
    return loss + ssim * (1.0 - metrics.ssim(image, target)) if ssim > 0 else loss

"""Image metrics. Images are `[H, W, C]` in `[0, 1]`."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def psnr(image: Tensor, target: Tensor) -> Tensor:
    """Peak signal-to-noise ratio in dB for a data range of 1."""
    return -10.0 * torch.log10(F.mse_loss(image, target))


def ssim(image: Tensor, target: Tensor, *, window: int = 11, sigma: float = 1.5) -> Tensor:
    """Mean structural similarity (Wang et al. 2004): Gaussian window 11 with sigma 1.5, K1 = 0.01, K2 = 0.03.

    Zero padding at the borders and the mean over all pixels and channels, as in fused-ssim. Differentiable; the
    reference for the fused SSIM kernel.
    """
    c1, c2 = 0.01**2, 0.03**2
    coords = torch.arange(window, dtype=image.dtype, device=image.device) - (window - 1) / 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    channels = image.shape[-1]
    kernel = (g[:, None] * g[None, :]).expand(channels, 1, window, window)

    def blur(x: Tensor) -> Tensor:
        return F.conv2d(x, kernel, padding=window // 2, groups=channels)

    x, y = image.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
    mu_x, mu_y = blur(x), blur(y)
    var_x, var_y, cov = blur(x * x) - mu_x**2, blur(y * y) - mu_y**2, blur(x * y) - mu_x * mu_y
    return (((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2))).mean()


class Lpips:
    """LPIPS (Zhang et al. 2018) through the optional `lpips` package.

    Args:
        net: Backbone, `"vgg"` or `"alex"`. Part of the protocol: numbers of different backbones do not compare.
        normalize: Map `[0, 1]` inputs to the `[-1, 1]` range the network was trained on. The numbers of
            the 3DGS paper are from `[0, 1]` images passed unchanged (says gsplat's trainer), so protocols that
            follow it set this to false.
    """

    def __init__(self, net: str = "vgg", *, normalize: bool = False, device: torch.device | str = "cpu") -> None:
        """Build the network (downloads its weights on first use)."""
        try:
            import lpips  # noqa: PLC0415
        except ImportError as e:
            msg = 'LPIPS needs the optional dependency: pip install "camelsplat[lpips]"'
            raise ImportError(msg) from e
        self.model = lpips.LPIPS(net=net, verbose=False).to(device).eval()
        self.normalize = normalize

    @torch.no_grad()
    def __call__(self, image: Tensor, target: Tensor) -> Tensor:
        """LPIPS distance of two `[H, W, 3]` images."""
        x, y = image.permute(2, 0, 1)[None].float(), target.permute(2, 0, 1)[None].float()
        return self.model(x, y, normalize=self.normalize).squeeze()

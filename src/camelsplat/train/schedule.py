"""Resolution scheduling: train on smaller images first, at the speed of the coarse structure they hold.

Written from Chen et al. 2025 ("DashGaussian: Optimizing 3D Gaussian Splatting in 200 Seconds"), section 4.2:
early in training the Gaussians can only fit the low frequencies of the images, so rendering them at full
resolution wastes time. The schedule gives each resolution a share of the steps in proportion to the energy of
the frequencies it adds: the image spectrum is measured once, and at step `t < until` training uses the coarsest
resolution whose band holds the fraction `t / until` of the spectral energy. From `until` on, it trains at full
resolution. Natural images keep most of their energy at low frequencies, so most of the early steps are coarse.
The number of resolutions, the coarsest one and when full resolution begins are our choice, and so is the energy:
squares without the mean colour. The paper adds up magnitudes (equation 2), which leaves the coarsest size much
earlier.

The schedule only changes the photo, the intrinsics and the image size of a view, so it works with every tier and every
loss; densification statistics are in normalised image units and stay comparable across sizes.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from camelsplat.data.scene import to_unit
from camelsplat.scene.gaussians import double
from camelsplat.train.mcmc import MCMCStrategy
from camelsplat.train.strategy import DefaultStrategy

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.data.view import View
    from camelsplat.train.run import Run

__all__ = ["ResolutionSchedule", "spectral_energy"]


def spectral_energy(images: list[Tensor], factors: list[float]) -> list[float]:
    """Fraction of the (non-DC) spectral energy of `images` `[H, W, C]` that each downscale factor keeps.

    A factor `r` keeps the frequencies up to `1 / (2 r)` cycles per pixel along both axes.
    """
    kept = torch.zeros(len(factors), dtype=torch.float64)
    total = torch.zeros((), dtype=torch.float64)
    for image in images:
        gray = double(image).mean(-1)
        power = torch.fft.fft2(gray - gray.mean()).abs().square()
        fy = torch.fft.fftfreq(gray.shape[0], dtype=torch.float64).abs()[:, None]
        fx = torch.fft.fftfreq(gray.shape[1], dtype=torch.float64).abs()[None, :]
        band = torch.maximum(fy, fx)
        total += power.sum()
        for i, r in enumerate(factors):
            kept[i] += power[band <= 0.5 / r].sum()
    return (kept / total.clamp_min(1e-30)).tolist()


class ResolutionSchedule:
    """Downscale the training images early in training, by the spectrum of the scene's images (DashGaussian).

    Args:
        max_factor: The coarsest downscale factor.
        levels: Number of resolutions from `max_factor` to 1, spaced evenly in log scale.
        until: Step from which training uses full resolution. By default, half of the steps up to the end of
            densification (the earliest end of the strategies, or the last step): coarse images hold less
            detail to densify for, and a schedule that ran to the end of densification ended garden 30k with
            1.8M Gaussians instead of 6.0M and 0.5 dB lower.
        views: Views sampled to measure the spectrum.
    """

    def __init__(self, max_factor: float = 4.0, levels: int = 5, until: int | None = None, views: int = 8) -> None:
        """See the class."""
        self.factors = [max_factor ** (1 - i / (levels - 1)) for i in range(levels)] if levels > 1 else [1.0]
        self.until = until
        self.views = views
        self.energy: list[float] = []

    def setup(self, run: Run) -> None:
        """Measure the spectrum of a few training images."""
        scene = run.scene
        if self.until is None:
            ends = [
                rule.window(run.steps)[1] for rule in run.strategy if isinstance(rule, (DefaultStrategy, MCMCStrategy))
            ]
            self.until = min([run.steps, *ends]) // 2
        count = len(scene)
        picks = sorted({round(i * (count - 1) / max(self.views - 1, 1)) for i in range(min(self.views, count))})
        self.energy = spectral_energy([to_unit(scene.raw(v), torch.float32) for v in picks], self.factors)

    def factor(self, step: int) -> float:
        """The downscale factor of a step."""
        if self.until is None or step >= self.until:
            return 1.0
        share = step / self.until
        return next((r for r, e in zip(self.factors, self.energy, strict=True) if e >= share), 1.0)

    def shrunk(self, view: View, step: int) -> View:
        """The view with its photo, intrinsics and size as this step wants them."""
        r = self.factor(step)
        if r == 1.0 or view.image is None:
            return view
        width, height = max(1, round(view.width / r)), max(1, round(view.height / r))
        image = F.interpolate(view.image.permute(2, 0, 1)[None], size=(height, width), mode="area")
        scale = torch.tensor([width / view.width, height / view.height, 1.0], dtype=view.K.dtype, device=view.K.device)
        image = image[0].permute(1, 2, 0).contiguous()
        return replace(view, K=view.K * scale[:, None], width=width, height=height, image=image)

    def state_dict(self) -> dict[str, Any]:
        """The measured spectrum, so a resumed run keeps its schedule."""
        return {"energy": self.energy, "until": self.until}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore `state_dict()`."""
        self.energy = list(state.get("energy", []))
        self.until = state.get("until", self.until)

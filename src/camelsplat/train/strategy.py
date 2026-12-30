"""Adaptive density control of vanilla 3DGS.

Written from Kerbl et al. 2023, section 5.2 and 7.1: densify Gaussians with a large average view-space position
gradient (clone the small ones, split the large ones into two with scales divided by 1.6), prune the nearly
transparent and the very large, and reset opacities periodically. The paper gives the threshold of 0.0002, the 1.6 and
the intervals of 100 and 3000 steps. What it leaves open is as in gsplat's `strategy/default.py` (Apache-2.0): the first
and last step, the sizes and opacities at which Gaussians are split, removed and reset, and the unit of the gradient,
normalised device coordinates (pixel gradient times half the image size). A clone stays where its original is, as in
gsplat; the paper moves it along the gradient.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from camelsplat.ops.reference import quat_to_rotmat
from camelsplat.scene.gaussians import curve_order

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.scene.gaussians import Gaussians
    from camelsplat.train.run import Run


COLLECTED = "collected."  # how the names of the statistics among the buffers begin


class Statistics:
    """How strongly the loss pulls at each Gaussian on the screen, summed since `reset`. From `Run.collect`."""

    def __init__(self, running: dict[tuple[int, str], Statistics], key: tuple[int, str], gaussians: Gaussians) -> None:
        """Start, or go on with, the sums of `key`; they live in the buffers of the set and follow it."""
        self._running, self._key = running, key
        self._set = weakref.ref(gaussians)  # `running` holds this object: a circle would keep the set in memory
        self._name = f"{COLLECTED}{key[0]}.{key[1]}."
        zeros = torch.zeros(len(gaussians), dtype=gaussians.params["means"].dtype, device=gaussians.device)
        gaussians.buffers.setdefault(self._name + "sum", zeros)
        gaussians.buffers.setdefault(self._name + "seen", zeros.clone())

    @property
    def _buffers(self) -> dict[str, Tensor]:
        gaussians = self._set()
        if gaussians is None:
            msg = "the set of Gaussians that was measured does not exist any more"
            raise RuntimeError(msg)
        return gaussians.buffers

    @property
    def total(self) -> Tensor:
        """Sum over the renders of the norm of the gradient, in normalised device coordinates `[N]`."""
        return self._buffers[self._name + "sum"]

    @property
    def seen(self) -> Tensor:
        """In how many renders each Gaussian was visible `[N]`."""
        return self._buffers[self._name + "seen"]

    def mean(self) -> Tensor:
        """The average over the renders that saw the Gaussian `[N]`."""
        return self.total / self.seen.clamp_min(1)

    def reset(self) -> None:
        """Start again from zero."""
        self.total.zero_()
        self.seen.zero_()

    def stop(self) -> None:
        """Measure no longer."""
        self._running.pop(self._key, None)
        for part in ("sum", "seen"):
            self._buffers.pop(self._name + part, None)


def halves(g: Gaussians, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Two Gaussians for each of `rows` that together keep its place, its shape and the light it blocks.

    The idea of cutting across the longest axis is from "Improving Densification in 3D Gaussian Splatting for
    High-Fidelity Rendering" (Deng et al. 2025); the numbers here follow from keeping moments. Along the longest axis
    each half has half the scale and sits at `sqrt(3) / 2` of it from the centre, so that the variance of the two is
    that of the one. Across it they are narrowed by 0.85 (there: 0.89). The opacity is the one whose two layers block as
    much as the Gaussian did.

    Returns:
        Centres `[2M, 3]`, log-scales `[2M, S]` and opacity logits `[2M]`: first all the one halves, then the others.
    """
    raw = g.params["scales"].detach()[rows]
    longest = raw.argmax(dim=-1, keepdim=True)
    axes = quat_to_rotmat(g.params["quats"].detach()[rows])
    direction = axes.gather(2, longest[:, None].expand(-1, 3, 1)).squeeze(-1)
    offset = math.sqrt(0.75) * raw.gather(1, longest).exp() * direction
    means = g.params["means"].detach()[rows]
    scales = (raw + math.log(0.85)).scatter(1, longest, raw.gather(1, longest) - math.log(2.0))
    opacities = 1.0 - (1.0 - g.get("opacities").detach()[rows]).sqrt()
    logits = torch.logit(opacities.clamp(1e-6, 1.0 - 1e-6))
    return torch.cat([means + offset, means - offset]), scales.repeat(2, 1), logits.repeat(2)


@torch.no_grad()
def halve(g: Gaussians, rows: Tensor) -> None:
    """Cut the Gaussians at `rows` (index or mask) in two across their longest axis (`halves`); the halves go last."""
    chosen = torch.zeros(len(g), dtype=torch.bool, device=g.device)
    chosen[g.checked(rows)] = True
    keep, rows = torch.nonzero(~chosen).squeeze(-1), torch.nonzero(chosen).squeeze(-1)
    means, scales, opacities = halves(g, rows)
    fresh = torch.arange(len(keep) + 2 * len(rows), device=g.device) >= len(keep)
    g.remap(torch.cat([keep, rows, rows]), fresh=fresh)
    g.params["means"][len(keep) :] = means
    g.params["scales"][len(keep) :] = scales
    g.params["opacities"][len(keep) :] = opacities


@dataclass(frozen=True)
class DefaultStrategy:
    """Clone, split, prune and reset as in the 3DGS paper: a rule, called with the run before every step.

    Attributes:
        grad_threshold: Average view-space gradient norm above which a Gaussian is densified.
        start: The set is refined after more than this many steps (first at `start + every` for the defaults).
        stop: Refinement and resets end at this step count, and with the last step of the run.
        every: Refine every this many steps.
        split_scale: Gaussians larger than this times the scene extent are split, smaller ones cloned.
        split_factor: A split divides the scales by this.
        prune_opacity: Gaussians below this opacity are removed.
        prune_scale: After the first reset, Gaussians larger than this times the scene extent are removed.
        reset_every: Opacities are capped at `reset_opacity` every this many steps; 0 for no resets, and no size limit.
        reset_opacity: The cap.
        absgrad: Measure the gradient as the sum of per-pixel absolute values (AbsGS, Ye et al. 2024): a large
            Gaussian over fine detail is pulled in opposite directions by its pixels, and the plain sum cancels.
            The values are larger, so raise `grad_threshold` with it (AbsGS: 0.0004, gsplat: 0.0008).
        long_axis: Densify by cutting every chosen Gaussian in two across its longest axis (`halves`) instead of
            cloning the small and splitting the large ones at random places.
    """

    grad_threshold: float = 2e-4
    start: int = 500
    stop: int = 15_000
    every: int = 100
    split_scale: float = 0.01
    split_factor: float = 1.6
    prune_opacity: float = 0.005
    prune_scale: float = 0.1
    reset_every: int = 3000
    reset_opacity: float = 0.01
    absgrad: bool = False
    long_axis: bool = False

    def window(self, steps: int) -> tuple[int, int]:  # noqa: ARG002
        """After which step the set is first refined, and where that ends, in a run of `steps` steps."""
        return self.start, self.stop

    def __call__(self, run: Run) -> None:
        """Measure, refine and reset on schedule."""
        (start, stop), step = self.window(run.steps), run.step
        if step >= stop:
            if step == stop:
                run.collect("absgrad" if self.absgrad else "grad").stop()
            return
        pull = run.collect("absgrad" if self.absgrad else "grad")
        if step > start and step % self.every == 0:
            self.refine(run, pull, large_prune=0 < self.reset_every < step)
        if self.reset_every and step and step % self.reset_every == 0:
            g = run.gaussians
            cap = torch.logit(torch.tensor(self.reset_opacity, dtype=g.params["opacities"].dtype)).item()
            g.assign("opacities", g.params["opacities"].clamp_max(cap))

    def refine(self, run: Run, pull: Statistics, *, large_prune: bool = False) -> None:
        """One round of densification and pruning from the accumulated statistics."""
        g, extent = run.gaussians, run.extent
        high = self.select(run, pull)
        if self.long_axis:
            halve(g, high)
        else:
            self._clone_and_split(run, high)
        drop = g.get("opacities") < self.prune_opacity
        if large_prune:
            drop |= g.get("scales").amax(dim=-1) > self.prune_scale * extent
        keep = torch.nonzero(~drop).squeeze(-1)
        g.remap(keep[curve_order(g.params["means"][keep])])
        pull.reset()

    def _clone_and_split(self, run: Run, high: Tensor) -> None:
        g, extent = run.gaussians, run.extent
        large = g.get("scales").amax(dim=-1) > self.split_scale * extent
        keep = torch.nonzero(~(high & large)).squeeze(-1)
        clone = torch.nonzero(high & ~large).squeeze(-1)
        split = torch.nonzero(high & large).squeeze(-1).repeat(2)
        if len(split):
            # Two samples of the Gaussian's own density replace it.
            scales = g.get("scales")[split]
            noise = torch.randn(scales.shape, generator=run.rng, dtype=torch.float64).to(scales)
            axes = quat_to_rotmat(g.params["quats"][split])[:, :, : scales.shape[1]]
            offsets = (axes @ (scales * noise)[..., None]).squeeze(-1)
            split_means = g.params["means"][split] + offsets
            split_scales = (scales / self.split_factor).log()
        fresh = torch.zeros(len(keep) + len(clone) + len(split), dtype=torch.bool, device=g.device)
        fresh[len(keep) :] = True
        g.remap(torch.cat([keep, clone, split]), fresh=fresh)
        if len(split):
            g.params["means"][-len(split) :] = split_means
            g.params["scales"][-len(split) :] = split_scales

    def select(self, run: Run, pull: Statistics) -> Tensor:  # noqa: ARG002
        """Which Gaussians to densify `[N]` bool; the place to change the rule."""
        return pull.mean() >= self.grad_threshold

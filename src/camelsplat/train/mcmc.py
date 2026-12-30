"""Densification as stochastic sampling: 3DGS as Markov chain Monte Carlo.

Written from Kheradmand et al. 2024 ("3D Gaussian Splatting as Markov Chain Monte Carlo"). The set of Gaussians is
treated as samples of a distribution over scenes: instead of cloning and splitting by a gradient threshold,

- noise is added to the centres after every step, shaped by each Gaussian's covariance and switched off for the
  opaque ones (section 3.3, eq. 7-8), so that Gaussians explore;
- dead Gaussians (opacity below a threshold) move onto live ones, drawn in proportion to opacity, and new ones are
  born the same way until a fixed budget is reached; opacity and scale of all copies are set so that the rendered
  image stays the same (section 3.4, eq. 9);
- L1 terms on opacity and scale make unused Gaussians die (section 3.5, eq. 10; means here, as in gsplat, not sums).

Adam's moments: a Gaussian that moves takes its own along, as in the paper, and one that is only copied keeps them.
Where a moved one lands they start again (as in gsplat), as do those of a new one. It matters: with fresh moments
everywhere, which makes the first steps three times as long, room lost 0.4 dB. Rounds end at step 25000 (as in gsplat).

The number of Gaussians is a setting (`budget`), not an outcome. There are no opacity resets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from camelsplat.ops import cuda
from camelsplat.ops.reference import covariance_3d
from camelsplat.scene.gaussians import curve_order, double
from camelsplat.train.settings import EXTENT

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.train.run import Run


def split_opacity_scale(opacities: Tensor, scales: Tensor, copies: Tensor, n_max: int = 51) -> tuple[Tensor, Tensor]:
    """Opacity and scale for `copies` Gaussians at one place that render like the one they replace (eq. 9).

    Args:
        opacities: Opacity of the Gaussian that is replaced `[M]`.
        scales: Its scales `[M, 3]`.
        copies: Number of Gaussians that take its place `[M]`, at least 1 (capped at `n_max`).
        n_max: Largest number of copies the sum is evaluated for.

    Returns:
        The opacity `1 - (1 - o)^(1 / n)` `[M]` and the scales `[M, 3]` of each copy.
    """
    o = double(opacities)
    n = copies.clamp(1, n_max).to(o.device)
    new = 1.0 - (1.0 - o) ** (1.0 / n)
    # denominator: sum_{i=1..n} sum_{k=0..i-1} C(i-1, k) (-1)^k new^(k+1) / sqrt(k+1)
    k = torch.arange(n_max, dtype=torch.float64, device=o.device)
    coefficients = torch.tensor(
        [
            [math.comb(i, j) * (-1.0) ** j / math.sqrt(j + 1) if j <= i else 0.0 for j in range(n_max)]
            for i in range(n_max)
        ],
        dtype=torch.float64,
        device=o.device,
    )
    powers = new[:, None] ** (k + 1.0)  # [M, n_max]
    inner = torch.cumsum(powers @ coefficients.T, dim=-1)  # [M, n_max], entry i: the sum up to n = i + 1
    denominator = inner.gather(1, (n - 1)[:, None]).squeeze(1)
    factor = torch.where(n > 1, o / denominator, torch.ones_like(o))
    return new.to(opacities), scales * factor.to(scales)[:, None]


@dataclass(frozen=True)
class MCMCStrategy:
    """Relocate, grow to a budget, and perturb, as in the 3DGS-MCMC paper.

    A run starts from opacities of 0.5 and scales of a tenth of the spacing, as in gsplat, unless its settings say
    otherwise.

    Attributes:
        budget: The number of Gaussians to end with: the set grows by `growth` per round until it is reached.
        start: Rounds begin after more than this many steps.
        stop: Rounds end at this step count, and with the last step of the run; the noise goes on.
        every: A round every this many steps.
        growth: Fraction of the current set born per round.
        min_opacity: Gaussians at or below this opacity count as dead.
        noise_lr: The noise is this times the means' learning rate times a sample of the Gaussian's covariance,
            with lengths in the unit of `EXTENT`.
        opacity_reg: Weight of the mean opacity in the loss.
        scale_reg: Weight of the mean scale in the loss, in the same unit.
    """

    init_opacity: ClassVar[float] = 0.5
    init_scale: ClassVar[float] = 0.1

    budget: int = 1_000_000
    start: int = 500
    stop: int = 25_000
    every: int = 100
    growth: float = 0.05
    min_opacity: float = 0.005
    noise_lr: float = 5e5
    opacity_reg: float = 0.01
    scale_reg: float = 0.01

    def window(self, steps: int) -> tuple[int, int]:  # noqa: ARG002
        """After which step the first round is, and where the rounds end."""
        return self.start, self.stop

    def penalty(self, run: Run) -> dict[str, Tensor]:
        """The L1 terms on opacity and scale."""
        g, terms = run.gaussians, {}
        if self.opacity_reg > 0:
            terms["opacity_reg"] = self.opacity_reg * g.get("opacities").mean()
        if self.scale_reg > 0:
            terms["scale_reg"] = self.scale_reg * EXTENT / run.extent * g.get("scales").mean()
        return terms

    def __call__(self, run: Run) -> None:
        """Relocate and grow on schedule; perturb the centres after every step."""
        if not any(rule is self for rule in run.strategy):
            msg = (
                "strategies.mcmc also brings start values and two terms of the loss, which a run reads from its list "
                "of rules: pass strategy=[strategies.mcmc(n), your_rule] instead of calling it"
            )
            raise RuntimeError(msg)
        if self.start < run.step < self.stop and run.step % self.every == 0:
            self.relocate(run)
            self.grow(run)
        if run.step:
            self.perturb(run)

    @staticmethod
    def _draw(run: Run, probabilities: Tensor, count: int) -> Tensor:
        """`count` indices drawn with replacement in proportion to `probabilities` (in `[0, 1]`)."""
        # Whole numbers, whose running sum does not depend on the order of the additions: reproducible on a GPU.
        total = torch.cumsum((double(probabilities.detach()).clamp(0, 1) * 2**32).to(torch.int64), dim=0)
        uniform = torch.rand(count, dtype=torch.float64, generator=run.rng).to(total.device)
        picks = (uniform * total[-1]).to(torch.int64)  # in [0, total)
        return torch.searchsorted(total, picks, right=True).to(probabilities.device)

    def _share(self, run: Run, sources: Tensor) -> None:
        """Set opacity and scale of the drawn `sources` for their new number of copies."""
        g = run.gaussians
        copies = torch.bincount(sources, minlength=len(g))[sources] + 1
        opacities, scales = split_opacity_scale(g.get("opacities")[sources], g.get("scales")[sources], copies)
        g.params["opacities"][sources] = torch.logit(opacities.clamp(self.min_opacity, 1.0 - 1e-6))
        g.params["scales"][sources] = scales.log()

    def relocate(self, run: Run) -> int:
        """Move the dead Gaussians onto live ones; returns how many moved."""
        g = run.gaussians
        opacities = g.get("opacities")
        dead = opacities <= self.min_opacity
        n_dead = int(dead.sum())
        if n_dead == 0 or n_dead == len(g):
            return 0
        alive = torch.nonzero(~dead).squeeze(-1)
        sources = alive[self._draw(run, opacities[alive], n_dead)]
        self._share(run, sources)
        for values in g.buffers.values():
            values[dead] = 0  # a new Gaussian has not been measured
        for name in g.params:
            values = g.params[name][sources]
            g.params[name][dead.nonzero().squeeze(-1)] = values
            g.assign(name, values, rows=sources)  # their moments start again
        return n_dead

    def grow(self, run: Run) -> int:
        """Add copies of Gaussians drawn by opacity, up to the budget; returns how many were added."""
        g = run.gaussians
        n = len(g)
        n_new = min(self.budget, math.ceil((1.0 + self.growth) * n)) - n
        if n_new <= 0:
            return 0
        sources = self._draw(run, g.get("opacities"), n_new)
        self._share(run, sources)
        index = torch.cat([torch.arange(n, device=g.device), sources])
        order = curve_order(g.params["means"][index])
        g.remap(index[order], fresh=order >= n)
        return n_new

    def perturb(self, run: Run) -> None:
        """Add covariance-shaped noise to the centres of the transparent Gaussians."""
        if self.noise_lr <= 0:
            return
        g = run.gaussians
        lr = next(group["lr"] for group in run.optimizer.param_groups if group["name"] == "means")
        means, amount = g.params["means"], lr * self.noise_lr * (EXTENT / run.extent) ** 2
        if means.is_cuda and run.backend != "reference":
            raw = (g.params["opacities"], g.params["scales"], g.params["quats"], means)
            args = (len(g), run.config.seed, run.step - 1, self.min_opacity, amount, *raw)
            cuda.launch("cs_mcmc_noise", means.device, cuda.blocks(len(g)), 256, args)
            return
        noise = torch.randn(means.shape, generator=run.rng, dtype=torch.float64).to(means)
        gate = torch.sigmoid(100.0 * (self.min_opacity - g.get("opacities")))
        covars = covariance_3d(g.get("scales"), g.params["quats"])
        means.add_((covars @ noise[..., None]).squeeze(-1) * (gate * amount)[:, None])

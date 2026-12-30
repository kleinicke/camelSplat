"""Densification towards a fixed number of Gaussians.

The idea is from Taming 3DGS (Mallick et al. 2024, sections 3.2 and 3.3): decide the final count beforehand, let the set
grow along a fixed curve, and at every round densify the Gaussians with the highest score instead of all above a
threshold. Training time and memory are then known before the run starts. This file is written from the paper's
description; the score and the curve are simpler than the paper's (see `BudgetStrategy`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from camelsplat.scene.gaussians import double
from camelsplat.train.strategy import DefaultStrategy

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.train.run import Run
    from camelsplat.train.strategy import Statistics

log = logging.getLogger(__name__)


def budget_curve(start: int, budget: int, progress: float) -> int:
    """The count the set may have at `progress` in [0, 1] of the densification phase.

    The same factor every round. Compared with adding most Gaussians early, each round then places them where a
    scene that is further along still needs them.
    """
    t = min(max(progress, 0.0), 1.0)
    return round(start * (budget / start) ** t)


@dataclass(frozen=True)
class BudgetStrategy(DefaultStrategy):
    """Cut the Gaussians that blur the most detail in two, with the set held to a growth curve that ends at `budget`.

    Each round may add as many Gaussians as the curve allows. They are drawn without replacement with probability
    proportional to the square (`focus`) of the score: the average absolute view-space gradient (AbsGS) times the
    square root of the number of views that saw the Gaussian, since a gradient confirmed by many views counts for more
    than one seen once. There is no gradient threshold: a round always uses what the curve allows. What pruning
    removes, the next round may add again.

    The defaults are what was best at one million Gaussians on garden and room:
    long-axis cuts (`halves`) instead of clones and random splits, and no opacity resets. All settings of
    `DefaultStrategy` can be changed, but `grad_threshold` is not used. In runs shorter than 30,000 steps `start` is
    earlier in proportion, and no run densifies beyond half of its steps, whatever `stop` says.

    Attributes:
        budget: The number of Gaussians to end with.
        focus: Exponent of the score: above 1 the draw favours the highest scores more.
        quiet: Do not say when the run is too short for the budget.
    """

    budget: int = 1_000_000
    focus: float = 2.0
    reset_every: int = 0
    absgrad: bool = True
    long_axis: bool = True
    quiet: bool = field(default=False, repr=False)

    def window(self, steps: int) -> tuple[int, int]:
        """A run shorter than 30,000 steps begins and ends in proportion, so that it has time to settle."""
        return min(self.start, self.start * steps // 30_000), min(self.stop, steps // 2)

    def __call__(self, run: Run) -> None:
        """Measure and refine on schedule; before the first step, say if the budget is out of reach."""
        if run.step == 0:
            start, stop = self.window(run.steps)
            count = expected = len(run.gaussians)
            for done in range(self.every, stop, self.every):
                if done > start:  # a round, which can double the set at most
                    expected += min(max(self._allowed(count, done, run.steps) - expected, 0), expected)
            if expected < self.budget and not self.quiet:
                text = "%d steps are too few for %d Gaussians: expect about %d. Take more steps, or a smaller budget"
                log.warning(text, run.steps, self.budget, expected)
        super().__call__(run)

    def _allowed(self, first: int, done: int, steps: int) -> int:
        """The count that a set of `first` Gaussians may have after the round at step `done`."""
        start, stop = self.window(steps)
        return budget_curve(first, self.budget, (done - start) / max(stop - self.every - start, 1))

    def select(self, run: Run, pull: Statistics) -> Tensor:
        """Draw the Gaussians to densify so that the set follows the curve."""
        g = run.gaussians
        count = len(g)
        allowed = self._allowed(run.state.setdefault("budget_from", count), run.step, run.steps) - count
        score = (pull.mean() * pull.seen.sqrt()) ** self.focus
        allowed = min(allowed, int((score > 0).sum()))
        chosen = torch.zeros(count, dtype=torch.bool, device=g.device)
        if allowed <= 0:
            return chosen
        # Gumbel top-k: the `allowed` largest of log(score) + Gumbel noise are a draw without replacement.
        score = double(score)
        uniform = torch.rand(count, generator=run.rng, dtype=torch.float64).clamp_min(1e-300).to(score.device)
        keys = score.log() - (-uniform.log()).log()
        chosen[keys.topk(allowed).indices.to(g.device)] = True
        return chosen

"""Rules that add and remove Gaussians, for the `strategy` of `camelsplat.fit` and `camelsplat.Run`.

    cs.fit(scene, strategy=strategies.budget(300_000, focus=1.0))
    cs.fit(scene, strategy=[strategies.classic(stop=10_000), my_rule])

A rule is any function that takes the run. It is called without gradients, before the first step and after every step
but the last, and changes `run.gaussians`; `run.collect` measures what most of them decide by.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from camelsplat.train.budget import BudgetStrategy
from camelsplat.train.mcmc import MCMCStrategy
from camelsplat.train.strategy import DefaultStrategy, halve

if TYPE_CHECKING:
    from camelsplat.train.run import Rule

__all__ = ["budget", "classic", "halve", "mcmc"]


def budget(n: int = 1_000_000, **settings: Any) -> Rule:  # noqa: ANN401
    """Grow to `n` Gaussians along a fixed curve, where the images need them (after Taming 3DGS).

    Settings and their defaults: `start=500`, `stop=15_000`, `every=100`, `focus=2.0`, `reset_every=0`, `absgrad=True`,
    `long_axis=True` and otherwise those of `classic`, of which `grad_threshold` is not used; see
    `camelsplat.train.budget.BudgetStrategy`.
    """
    return BudgetStrategy(budget=n, **settings)


def classic(**settings: Any) -> Rule:  # noqa: ANN401
    """Clone, split, prune and reset as in the 3DGS paper; the number of Gaussians is what comes out.

    Settings and their defaults: `grad_threshold=2e-4`, `start=500`, `stop=15_000`, `every=100`, `prune_opacity=0.005`,
    `reset_every=3000` and more; see `camelsplat.train.strategy.DefaultStrategy`.
    """
    return DefaultStrategy(**settings)


def mcmc(n: int = 1_000_000, **settings: Any) -> Rule:  # noqa: ANN401
    """3DGS as Markov chain Monte Carlo: relocate the dead, grow to `n`, add noise.

    Settings and their defaults: `start=500`, `stop=25_000`, `every=100`, `growth=0.05`, `noise_lr=5e5`,
    `opacity_reg=0.01`, `scale_reg=0.01` and more; see `camelsplat.train.mcmc.MCMCStrategy`.
    """
    return MCMCStrategy(budget=n, **settings)

"""Resolution schedule: coarse images early, full size from `until` on, and training runs through it."""

from typing import Any

import torch

from camelsplat import Run, strategies
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.train.schedule import spectral_energy


def test_spectral_energy_grows_with_resolution() -> None:
    g = torch.Generator().manual_seed(0)
    noise = torch.rand(64, 64, 3, generator=g)
    smooth = torch.nn.functional.avg_pool2d(noise.permute(2, 0, 1)[None], 9, 1, 4)[0].permute(1, 2, 0)
    factors = [4.0, 2.0, 1.0]
    white, low = spectral_energy([noise], factors), spectral_energy([smooth], factors)
    assert white == sorted(white)
    assert abs(white[-1] - 1) < 1e-9
    assert abs(white[0] - 1 / 16) < 0.03  # white noise spreads its energy evenly
    assert low[0] > 0.5  # a smooth image keeps most of it at low frequencies


def test_schedule_shrinks_early_steps_and_trains() -> None:
    scene, _ = synthetic_scene(n_gaussians=120, n_views=4, size=48)
    run = Run(scene, strategy=None, steps=40, sh_degree=0, resolution_schedule=4)
    schedule = run._schedule
    assert schedule.until == 20
    assert schedule.factor(0) == 4.0
    assert schedule.factor(20) == 1.0
    assert [schedule.factor(s) for s in range(20)] == sorted((schedule.factor(s) for s in range(20)), reverse=True)
    view = next(run.views())
    assert (view.width, view.height) == (12, 12)
    assert view.image is not None
    assert view.image.shape == run.render(view).image.shape == (12, 12, 3)
    assert float(view.K[0, 0]) == float(scene.Ks[0, 0, 0]) / 4
    run.train()
    assert torch.isfinite(run.losses["loss"])


def test_full_size_halfway_through_densification() -> None:
    scene, _ = synthetic_scene(n_gaussians=120, n_views=4, size=48)

    def until(strategy: Any, **settings: Any) -> int:
        return Run(scene, strategy=strategy, steps=100, resolution_schedule=4, **settings)._schedule.until

    assert until(strategies.classic(stop=60)) == 30
    assert until("budget") == 25  # it ends at half of a short run, not at its default
    assert until([strategies.classic(stop=60), lambda _: None]) == 30
    assert until("budget", resolution_until=7) == 7

"""Densification strategies and the Mip-Splatting filters, on the reference tier."""

import inspect
import logging
import math
from typing import Any

import pytest
import torch

from camelsplat import Run, from_points, render, strategies
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.eval.metrics import psnr
from camelsplat.ops import cuda
from camelsplat.ops import reference as ref
from camelsplat.render import filtered
from camelsplat.train import mip
from camelsplat.train.budget import BudgetStrategy, budget_curve
from camelsplat.train.mcmc import MCMCStrategy, split_opacity_scale
from camelsplat.train.mip import bake, sampling_rate
from camelsplat.train.refine import PoseRefinement
from camelsplat.train.strategy import DefaultStrategy, halves

F64 = torch.float64


def _mean_psnr(run: Run) -> float:
    scene, g = run.scene, run.gaussians
    values = []
    with torch.no_grad():
        for i in range(len(scene)):
            out = render(g, scene.view(i))
            values.append(psnr(out.image.clamp(0, 1), scene.image(i).to(out.image)))
    return float(torch.stack(values).mean())


def _small_run(strategy: object, steps: int = 200, *, mip: bool = False) -> tuple[Run, int, float]:
    scene, _ = synthetic_scene(n_gaussians=60, n_views=8, size=32)
    assert scene.points is not None
    assert scene.point_colors is not None
    init = from_points(scene.points[::4], scene.point_colors[::4], sh_degree=1)
    rule: Any = strategy
    run = Run(scene, gaussians=init, strategy=rule, steps=steps, sh_degree=1, sh_degree_interval=50, mip=mip)
    return run, len(run.gaussians), _mean_psnr(run)


def test_absolute_gradient_bounds_the_gradient() -> None:
    torch.manual_seed(0)
    n = 30
    means = torch.randn(n, 3, dtype=F64) * 0.5
    means.requires_grad_()
    quats = torch.randn(n, 4, dtype=F64)
    scales = torch.rand(n, 3, dtype=F64) * 0.3 + 0.05
    viewmat = torch.eye(4, dtype=F64)
    viewmat[2, 3] = 4.0
    K = torch.tensor([[30.0, 0, 12], [0, 30.0, 12], [0, 0, 1]], dtype=F64)
    target = torch.rand(24, 24, 3, dtype=F64)
    opacities, colors = torch.full((n,), 0.6, dtype=F64), torch.rand(n, 3, dtype=F64)
    out = ref.render(means, quats, scales, opacities, colors, viewmat, K, 24, 24, absgrad=True)
    (out.image - target).abs().sum().backward()
    grad, absolute = out.means2d.grad, out.means2d_abs
    assert grad is not None
    assert absolute is not None
    assert not absolute.requires_grad
    assert bool((absolute >= grad.abs() - 1e-12).all())
    assert float(absolute.sum()) > 1.2 * float(grad.abs().sum())


@pytest.mark.slow
def test_default_strategy_with_absolute_gradients_densifies() -> None:
    strategy = DefaultStrategy(start=49, every=50, stop=160, grad_threshold=6e-3, absgrad=True)
    run, n_start, before = _small_run(strategy, steps=300)
    run.train()
    assert len(run.gaussians) > 2 * n_start
    assert _mean_psnr(run) > before + 3


@pytest.mark.parametrize(
    "strategy",
    [DefaultStrategy(start=0, every=20, reset_every=20, grad_threshold=0.0), MCMCStrategy(start=0, every=20)],
)
def test_the_last_step_leaves_the_scene_as_trained(strategy: DefaultStrategy | MCMCStrategy) -> None:
    """A run that ends on a reset or a refinement step: nothing could train on what they change."""
    run, n_start, _ = _small_run(strategy, steps=20)
    run.train()
    assert len(run.gaussians) == n_start
    assert float(run.gaussians.get("opacities").detach().max()) > 0.05


def test_a_short_budget_run_grows_and_says_how_far_it_gets(caplog: pytest.LogCaptureFixture) -> None:
    def said() -> list[str]:
        return [message for message in caplog.messages if "too few" in message]

    caplog.set_level(logging.WARNING, "camelsplat")
    strategy = BudgetStrategy(budget=1000)
    run, n_start, _ = _small_run(strategy, steps=600)
    assert strategy.window(600) == (10, 300)
    assert said() == [
        f"600 steps are too few for 1000 Gaussians: expect about {4 * n_start}. Take more steps, or a smaller budget"
    ]  # two rounds
    caplog.clear()
    _small_run(strategies.budget(1000, quiet=True), steps=600)
    assert not said()
    run, n_start, _ = _small_run(strategies.budget(1000, every=10), steps=80)
    run.train()
    assert 3 * n_start < len(run.gaussians) <= 8 * n_start  # three rounds
    caplog.clear()
    _small_run(strategy := BudgetStrategy(budget=40), steps=2000)
    assert strategy.window(2000) == (33, 1000)
    late = BudgetStrategy(start=3000)  # a start of your own is kept, in proportion as the usual one is
    assert [late.window(steps) for steps in (30_000, 6000, 60_000)] == [(3000, 15_000), (600, 3000), (3000, 15_000)]
    assert not said()


def test_a_short_run_learns_all_colour_degrees_in_proportion() -> None:
    settings = _small_run(None, steps=7000)[0].config
    settings.sh_degree, settings.sh_degree_interval = 3, None
    assert [settings.active_sh_degree(step) for step in (0, 232, 233, 466, 699, 6999)] == [0, 0, 1, 2, 3, 3]
    settings.steps = 60_000
    assert [settings.active_sh_degree(step) for step in (999, 1000, 3000)] == [0, 1, 3]
    settings.sh_degree_interval = 10
    assert settings.active_sh_degree(20) == 2
    settings.sh_degree_interval = 0
    assert settings.active_sh_degree(0) == 3


def test_split_keeps_one_copy_and_matches_the_closed_form_for_two() -> None:
    o = torch.tensor([0.3, 0.9], dtype=F64)
    s = torch.rand(2, 3, dtype=F64) + 0.1
    same_o, same_s = split_opacity_scale(o, s, torch.tensor([1, 1]))
    assert torch.allclose(same_o, o)
    assert torch.allclose(same_s, s)
    new_o, new_s = split_opacity_scale(o, s, torch.tensor([2, 2]))
    assert torch.allclose(1 - (1 - new_o) ** 2, o)  # two copies in a row block as much light as the one
    denominator = new_o + (new_o - new_o**2 / math.sqrt(2))
    assert torch.allclose(new_s, s * (o / denominator)[:, None])
    assert bool((new_s < s).all())


@pytest.mark.parametrize(
    "options",
    [
        {"strategy": BudgetStrategy(budget=90, start=5, every=10)},
        {"strategy": DefaultStrategy(start=5, every=10, reset_every=30, grad_threshold=1e-3)},
        {"strategy": MCMCStrategy(budget=90, start=5, every=10, growth=0.3)},
        {"strategy": None, "pose_opt": PoseRefinement(lr=1e-3, start=5)},
        {"strategy": None, "mip": True},
    ],
    ids=["budget", "classic", "mcmc", "pose_opt", "mip"],
)
def test_the_unit_of_length_does_not_matter(options: dict[str, Any]) -> None:
    """COLMAP's unit is arbitrary: the same scene, eight times as large, trains to the same picture."""
    runs = []
    for size in (1.0, 8.0):
        scene, _ = synthetic_scene(n_gaussians=60, n_views=8, size=32)
        assert scene.points is not None
        scene.points = scene.points[::2] * size
        scene.point_colors = None if scene.point_colors is None else scene.point_colors[::2]
        scene.viewmats = scene.viewmats.clone()
        scene.viewmats[:, :3, 3] *= size
        runs.append(Run(scene, steps=60, sh_degree=1, sh_degree_interval=20, **options))
        runs[-1].train()
    small, large = runs
    assert len(small.gaussians) == len(large.gaussians)
    assert torch.allclose(8 * small.gaussians.get("scales"), large.gaussians.get("scales"), rtol=0.02, atol=1e-3)
    for i in range(len(small.scene)):
        images = [run.render(run.scene.view(i)).image for run in runs]
        assert float((images[0] - images[1]).abs().max()) < 0.01


def test_mcmc_relocates_the_dead_and_grows_to_the_budget() -> None:
    strategy = MCMCStrategy(budget=40, start=0, every=10, noise_lr=0.0)
    run, n_start, _ = _small_run(strategy, steps=10)
    g = run.gaussians
    g.params["opacities"].data[:5] = -10.0
    means_before = g.params["means"].detach().clone()
    g.buffers["label"] = torch.ones(len(g))
    with torch.no_grad():
        assert strategy.relocate(run) == 5
    assert g.buffers["label"].tolist() == [0.0] * 5 + [1.0] * (len(g) - 5)
    assert bool((g.get("opacities") >= strategy.min_opacity - 1e-9).all())
    moved = g.params["means"][:5]
    assert bool((torch.cdist(moved, means_before[5:]).amin(dim=1) == 0).all())  # each sits on a live one
    with torch.no_grad():
        assert strategy.grow(run) == math.ceil(1.05 * n_start) - n_start
        for _ in range(60):
            strategy.grow(run)
    assert len(g) == 40
    assert all(len(p) == 40 for p in g.params.values())


def test_mcmc_relocates_to_the_current_colours() -> None:
    """The fused tier postpones SH updates; they are applied when an attribute is about to be written."""
    strategy = MCMCStrategy(budget=40, start=0, every=10, noise_lr=0.0)
    run, _, _ = _small_run(strategy, steps=10)
    g = run.gaussians
    g.params["opacities"].data[:5] = -10.0
    pending = [True]

    def settle() -> None:
        if pending:
            pending.clear()
            g.params.raw["sh0"].data += 1.0

    g.params.settle = settle
    with torch.no_grad():
        strategy.relocate(run)
    assert not pending
    source = torch.cdist(g.params["means"][:5], g.params["means"][5:]).argmin(dim=1) + 5
    assert torch.equal(g.params["sh0"][:5], g.params["sh0"][source])


def test_mcmc_starts_moments_again_only_where_a_gaussian_lands() -> None:
    """With fresh moments for all that is touched, room of Mip-NeRF 360 lost 0.4 dB."""
    strategy = MCMCStrategy(budget=40, start=0, every=10, noise_lr=0.0)
    run, n, _ = _small_run(None, steps=10)
    g = run.gaussians

    def moments(name: str) -> torch.Tensor:
        return run.optimizer.state[g.params[name]]["exp_avg"].reshape(len(g), -1).clone()

    run.train(until=5)
    for state in run.optimizer.state.values():
        state["exp_avg"].fill_(1.0)
    g.params["opacities"].data[:5] = -10.0
    with torch.no_grad():
        strategy.relocate(run)
        landed = torch.cdist(g.params["means"][:5], g.params["means"][5:]).argmin(dim=1) + 5
        expected = torch.ones(n)
        expected[landed] = 0.0
        for name in g.params:
            assert torch.equal(moments(name).amax(-1), expected), name
        g.buffers["row"] = torch.arange(1, n + 1)  # goes along with the rows and is 0 for the new ones
        added = strategy.grow(run)
    row = g.buffers["row"]
    assert int((row == 0).sum()) == added > 0
    for name in g.params:
        assert torch.equal(moments(name).amax(-1), torch.cat([torch.zeros(1), expected])[row]), name


@pytest.mark.parametrize("strategy", [MCMCStrategy(), DefaultStrategy(start=0, every=3, reset_every=2)])
def test_a_single_photo_trains(strategy: DefaultStrategy | MCMCStrategy) -> None:
    """The distance of the cameras from their middle, the unit of many settings, is 0."""
    scene = synthetic_scene(n_gaussians=60, n_views=4, size=16)[0].subset([1])
    assert scene.extent() == 0
    options: dict[str, Any] = {"pose_opt": PoseRefinement(start=0)}
    run = Run(scene, strategy=strategy, steps=5, sh_degree=1, **options)
    run.train(until=1)
    start = run.gaussians.get("means").detach().clone()
    run.train(until=2)
    assert not torch.equal(run.gaussians.get("means"), start)
    run.train()
    assert bool((run.scene.viewmats != scene.viewmats)[0, :3].all())  # turned and moved


def test_mcmc_draws_in_proportion_to_the_opacity() -> None:
    run, _, _ = _small_run(None, steps=1)
    picks = MCMCStrategy._draw(run, torch.tensor([0.0, 0.25, 0.75, 0.0]), 20_000)
    assert torch.bincount(picks, minlength=4).tolist() == pytest.approx([0, 5000, 15_000, 0], abs=300)


@pytest.mark.slow
def test_mcmc_training_improves() -> None:
    strategy = MCMCStrategy(budget=60, start=20, every=20, stop=160, growth=0.3, opacity_reg=0.001, scale_reg=0.001)
    run, _, before = _small_run(strategy, steps=300)
    run.train()
    assert len(run.gaussians) == 60
    assert _mean_psnr(run) > before + 2.5


def test_sampling_rate_is_focal_over_depth_of_the_closest_camera_that_sees_the_point() -> None:
    near, far = torch.eye(4, dtype=F64), torch.eye(4, dtype=F64)
    near[2, 3], far[2, 3] = 2.0, 8.0
    K = torch.tensor([[40.0, 0, 16], [0, 50.0, 16], [0, 0, 1]], dtype=F64)
    points = {
        (0.0, 0.0, 0.0): 25.0,
        (0.0, 0.0, 50.0): 50.0 / 52.0,
        (0.0, 0.0, -5.0): 50.0 / 3.0,  # behind the first camera
        (0.7, 0.0, 0.0): 25.0,  # pixel 30 of 32
        (0.9, 0.0, 0.0): 50.0 / 8.0,  # pixel 34 of the first camera, inside the second
        (100.0, 0.0, 0.0): 0.0,
    }
    means = torch.tensor(list(points), dtype=F64)
    for chunk in (1, 1 << 22):
        rate = sampling_rate(means, torch.stack([near, far]), torch.stack([K, K]), [(32, 32)] * 2, chunk=chunk)
        assert torch.allclose(rate, torch.tensor(list(points.values()), dtype=F64))


def test_filter_uses_the_near_plane_of_the_renderer() -> None:
    for function in (ref.project_pinhole, ref.render, cuda.render):
        assert inspect.signature(function).parameters["near"].default == mip.NEAR


def test_filter_of_an_unseen_gaussian_follows_the_nearest_camera() -> None:
    run, _, _ = _small_run(None, steps=1, mip=True)
    g, scene = run.gaussians, run.scene
    centers = scene.camera_centers()
    # Two above the first camera, out of sight of all, and the camera's own place.
    g.params["means"].data[:2] = torch.stack([centers[0] + torch.tensor([0.0, 0.0, 2.0]), centers[0]])
    unseen = g.params["means"].detach()[:1]
    assert float(sampling_rate(unseen, scene.viewmats, scene.Ks, scene.sizes)) == 0
    run._mip.forget()
    run._mip.refresh(run)
    size = g.buffers["filter3d"]
    nearest = float((centers - unseen).norm(dim=1).min())
    assert float(size[0]) == pytest.approx(0.2**0.5 * nearest / float(scene.Ks[0, 0, 0]), rel=1e-4)
    assert bool((size > 0).all())
    assert bool(torch.isfinite(size).all())


def test_filter_widens_small_gaussians_and_keeps_their_mass() -> None:
    run, _, _ = _small_run(None, steps=5, mip=True)
    g = run.gaussians
    size = g.buffers["filter3d"]
    assert size.shape == (len(g),)
    assert bool((size > 0).all())
    scales, opacities = filtered(g.get("scales"), g.get("opacities"), size)
    assert bool((scales > g.get("scales")).all())
    assert bool((scales >= size[:, None]).all())
    mass, mass_filtered = g.get("opacities") * g.get("scales").prod(-1), opacities * scales.prod(-1)
    assert torch.allclose(mass, mass_filtered)
    run.train()
    assert math.isfinite(_mean_psnr(run))
    expected = filtered(g.get("scales"), g.get("opacities"), g.buffers["filter3d"])
    bake(g)
    assert "filter3d" not in g.buffers
    assert torch.allclose(g.get("scales"), expected[0])
    assert torch.allclose(g.get("opacities"), expected[1], atol=1e-6)


def test_filters_have_finite_gradients_for_huge_and_vanishing_gaussians() -> None:
    """A Gaussian right before a camera is a million pixels wide; one that lost all its size is below 1e-13."""
    pixels = torch.logspace(-3, 7, 11)
    conics = torch.stack([1 / (pixels**2 + 0.3), 0 * pixels, 1 / (0.01 * pixels**2 + 0.3)], dim=-1).requires_grad_()
    factor = cuda.compensation(conics, 0.3)
    exact = 1 / ((1 + 0.3 / pixels.double() ** 2) * (1 + 30 / pixels.double() ** 2)).sqrt()
    assert torch.allclose(factor.double(), exact.clamp_min(0.005), atol=1e-4)
    scales = torch.tensor([[1e-2] * 3, [1e-9] * 3, [1e-20, 1e-13, 1e-2]], requires_grad=True)
    sizes, opacities = filtered(scales, torch.full((3,), 0.5), torch.full((3,), 1e-3))
    (factor.sum() + sizes.sum() + opacities.sum()).backward()
    for gradient in (conics.grad, scales.grad):
        assert gradient is not None
        assert bool(torch.isfinite(gradient).all())


def test_compensation_from_conics_matches_the_projection() -> None:
    torch.manual_seed(1)
    n = 50
    means = torch.randn(n, 3, dtype=F64) * 0.5
    covars = ref.covariance_3d(torch.rand(n, 3, dtype=F64) * 0.2 + 0.001, torch.randn(n, 4, dtype=F64))
    viewmat = torch.eye(4, dtype=F64)
    viewmat[2, 3] = 4.0
    K = torch.tensor([[30.0, 0, 12], [0, 30.0, 12], [0, 0, 1]], dtype=F64)
    proj = ref.project_pinhole(means, covars, viewmat, K, 24, 24, eps2d=0.1)
    assert torch.allclose(cuda.compensation(proj.conics, 0.1), proj.compensation.clamp_min(0.005), atol=1e-9)


def test_halves_keep_place_shape_and_blocked_light() -> None:
    torch.manual_seed(0)
    g = from_points(torch.randn(5, 3, dtype=F64), torch.rand(5, 3, dtype=F64))
    g.params["scales"].data = torch.randn(5, 3, dtype=F64)
    g.params["quats"].data = torch.randn(5, 4, dtype=F64)
    rows = torch.tensor([1, 4])
    means, scales, opacities = halves(g, rows)
    first, second = means.chunk(2)
    assert torch.allclose((first + second) / 2, g.params["means"][rows])
    o = torch.sigmoid(opacities[:2])
    assert torch.allclose(1 - (1 - o) ** 2, g.get("opacities")[rows])
    axes = ref.quat_to_rotmat(g.params["quats"][rows])
    along = (axes.transpose(1, 2) @ ((first - second) / 2)[..., None]).squeeze(-1)  # in the Gaussian's own frame
    variance, longest = scales[:2].exp() ** 2 + along**2, g.params["scales"][rows].argmax(dim=-1)
    old = g.get("scales")[rows] ** 2
    for i, axis in enumerate(longest.tolist()):
        assert float(variance[i, axis]) == pytest.approx(float(old[i, axis]))
        assert all(float(variance[i, j]) == pytest.approx(0.85**2 * float(old[i, j])) for j in range(3) if j != axis)


def test_halve_cuts_in_place_by_index_or_mask() -> None:
    torch.manual_seed(0)
    g = from_points(torch.randn(5, 3), torch.rand(5, 3))
    g.optimizer()
    means, mask = g.get("means").detach().clone(), torch.tensor([False, True, False, False, True])
    by_mask = g.copy()
    strategies.halve(g, torch.tensor([1, 4]))
    strategies.halve(by_mask, mask)
    assert torch.equal(g.params["means"], by_mask.params["means"])
    assert len(g) == 7
    assert torch.equal(g.params["means"][:3], means[~mask])
    assert torch.allclose((g.params["means"][3:5] + g.params["means"][5:]) / 2, means[mask], atol=1e-6)


def test_budget_curve_grows_by_the_same_factor_up_to_the_budget() -> None:
    assert budget_curve(100, 1000, 0.0) == 100
    assert budget_curve(100, 1000, 1.0) == 1000
    assert budget_curve(100, 1000, 0.5) == 316
    assert budget_curve(100, 1000, 2.0) == 1000


@pytest.mark.parametrize(("long_axis", "focus"), [(False, 1.0), (True, 2.0)])
def test_budget_strategy_ends_near_the_budget_and_improves(long_axis: bool, focus: float) -> None:  # noqa: FBT001
    strategy = BudgetStrategy(
        start=49, every=50, stop=260, budget=150, prune_opacity=0.0, long_axis=long_axis, focus=focus
    )
    run, n_start, before = _small_run(strategy, steps=520)
    assert n_start < 150
    run.train()
    assert len(run.gaussians) == 150
    assert _mean_psnr(run) > before + 3

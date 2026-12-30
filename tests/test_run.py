"""The rules of a run and of `render`: one test each, on the reference tier or on stand-ins for the kernels."""

from __future__ import annotations

import dataclasses
import gc
import inspect
import logging
import weakref
from pathlib import Path  # noqa: TC003 (pytest resolves the annotation of tmp_path)
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch

import camelsplat as cs
from camelsplat import strategies
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.eval.metrics import ssim
from camelsplat.ops import cuda
from camelsplat.train import loss as losses
from camelsplat.train.refine import AppearanceCorrection, PoseRefinement
from camelsplat.train.run import NeedsCuda, photometric
from camelsplat.train.settings import EXTENT, Settings, TrainConfig
from fakes import FakeKernels

if TYPE_CHECKING:
    from collections.abc import Mapping

GROWS: dict[str, Any] = {"start": 3, "every": 4, "stop": 20}
OPTIONS: dict[str, Any] = {  # the last two would begin at steps 500 and 1000
    "dropout": 0.2,
    "mip": True,
    "pose_opt": PoseRefinement(start=2),
    "appearance": AppearanceCorrection(start=2),
}


def _scene(size: int = 16) -> cs.Scene:
    return synthetic_scene(n_gaussians=60, n_views=6, size=size)[0]


def _run(scene: cs.Scene | None = None, **as_run: Any) -> cs.Run:
    defaults: dict[str, Any] = {"strategy": None, "steps": 12, "sh_degree": 1, "sh_degree_interval": 4}
    return cs.Run(_scene() if scene is None else scene, **{**defaults, **as_run})


def _bytes(gaussians: cs.Gaussians, folder: Path) -> bytes:
    cs.save(gaussians, folder / "g.ply")
    return (folder / "g.ply").read_bytes()


@pytest.fixture
def kernels(monkeypatch: pytest.MonkeyPatch) -> FakeKernels:
    """Stand-ins for the kernels, so that the tiers of the GPU run here."""
    fake = FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    monkeypatch.setattr(losses, "on_kernels", lambda _image: True)
    return fake


def _fused(**as_run: Any) -> cs.Run:
    """A run on the fused tier that may change, as `backend="auto"` gives it on a GPU."""
    run = _run(backend="fused", **as_run)
    run._auto = True
    return run


# ------------------------------------------------------------------------------------ render and the loss


def test_own_values_replace_those_of_the_set() -> None:
    scene, g = synthetic_scene(size=16)
    view = scene[0]
    stored: dict[str, Any] = {name: g.get(name) for name in ("means", "quats", "scales", "opacities")}
    colors = torch.rand(len(g), 3, generator=torch.Generator().manual_seed(0))
    plain = cs.render(g, view)
    assert torch.equal(cs.render(g, view, **stored).image, plain.image)
    moved = cs.render(g, view, means=stored["means"] + 0.1)
    assert not torch.equal(moved.image, plain.image)
    lit = cs.render(g, view, colors=colors, extras={"same": colors})
    assert torch.allclose(lit.image, lit.extras["same"], atol=1e-6)  # blended as they are, without SH
    half: dict[str, Any] = {name: value[::2] for name, value in stored.items()}
    assert cs.render(g, view, **half, colors=colors[::2]).means2d.shape == (75, 2)  # all five: any number
    with pytest.raises(ValueError, match=r"150 Gaussians.*needs all five"):
        cs.render(g, view, **half)
    for name, wrong in (("opacities", colors[:, :1]), ("extras", colors[:9]), ("extras", colors[:, 0])):
        own: dict[str, Any] = {name: {"extras": wrong} if name == "extras" else wrong}
        with pytest.raises(ValueError, match=rf"{name} have to be \[150.*, one row per Gaussian, got"):
            cs.render(g, view, **own)
    g.buffers["filter3d"] = torch.full((len(g),), 0.01)
    with pytest.raises(ValueError, match="3D filter"):
        cs.render(g, view, scales=stored["scales"])


def test_how_much_a_gaussian_adds_to_a_picture_is_a_gradient() -> None:
    """What docs/experiments.md (4) says about a column of ones."""
    scene, gaussians = synthetic_scene(n_gaussians=30, n_views=4, size=16)
    ones = torch.ones(len(gaussians), 1, requires_grad=True)
    out = cs.render(gaussians, scene[0], extras={"share": ones})
    assert out.contribution is not None
    assert torch.allclose(torch.autograd.grad(out.extras["share"].sum(), ones)[0][:, 0], out.contribution, atol=1e-4)


def test_image_loss() -> None:
    a, b = torch.rand(2, 16, 20, 3, generator=torch.Generator().manual_seed(0))
    a.requires_grad_()
    expected = 0.7 * (a - b).abs().mean() + 0.3 * (1 - ssim(a, b))
    assert float(cs.image_loss(a, b, ssim=0.3).detach()) == pytest.approx(float(expected.detach()), rel=1e-6)
    assert torch.equal(cs.image_loss(a, b, ssim=0), (a - b).abs().mean())
    with pytest.raises(
        ValueError, match=r"\[16, 20, 3\] with a photo of the same shape, got one of shape \[8, 20, 3\]"
    ):
        cs.image_loss(a, b[:8])
    with pytest.raises(ValueError, match="got none"):
        cs.image_loss(a, None)


def test_a_rate_of_zero_holds_values_still_and_a_flag_is_refused() -> None:
    scene, gaussians = synthetic_scene(n_gaussians=20, n_views=2, size=16)
    run = cs.Run(scene, gaussians=gaussians, strategy=None, steps=3)
    for group in run.optimizer.param_groups:
        if group["name"] in {"means", "scales"}:
            group["lr"] = 0.0
    run.train()
    for name in ("means", "scales", "quats", "opacities", "sh0"):
        assert torch.equal(run.gaussians.params[name], gaussians.params[name]) == (name in {"means", "scales"}), name
    gaussians.params["means"].requires_grad_(False)  # noqa: FBT003
    with pytest.raises(ValueError, match=r"means: requires_grad=False does not hold values still. Set the rate"):
        cs.Run(scene, gaussians=gaussians)


def test_a_budget_may_be_written_as_1e6_and_a_scene_without_points_is_named() -> None:
    scene, _ = synthetic_scene(n_gaussians=50, size=16)
    assert len(cs.Run(scene, budget=cast("int", 2e1)).gaussians) == 20
    assert scene.points is not None
    assert scene.point_colors is not None
    scene.points, scene.point_colors = scene.points[:0], scene.point_colors[:0]
    with pytest.raises(ValueError, match="there is no point cloud to start from"):
        cs.Run(scene)


def test_a_checkpoint_is_whole_or_the_one_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = cs.Run(synthetic_scene(size=16)[0], steps=4)
    run.save(tmp_path / "run.pt")
    before = (tmp_path / "run.pt").read_bytes()

    def killed(_: object, path: Path) -> None:
        path.write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", killed)
    with pytest.raises(KeyboardInterrupt):
        run.save(tmp_path / "run.pt")
    assert (tmp_path / "run.pt").read_bytes() == before


def test_the_photo_can_have_a_gradient_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """Of a gain that is learned on it, or because the two were given in the other order: the kernel has none."""
    a, b = torch.rand(2, 16, 20, 3, generator=torch.Generator().manual_seed(0))
    gain = torch.ones(3, requires_grad=True)
    want = torch.autograd.grad(cs.image_loss(a, b * gain), gain)[0]
    monkeypatch.setattr("camelsplat.train.loss.on_kernels", lambda _: True)
    assert torch.equal(torch.autograd.grad(cs.image_loss(a, b * gain), gain)[0], want)
    assert want.abs().min() > 0


def test_a_backward_pass_outside_of_the_block_is_as_deterministic_as_the_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    scene, g = synthetic_scene(size=16)
    with cuda.deterministic():
        out = cs.render(g, scene[0], backend="cuda")
    out.image.sum().backward()
    assert "cs_raster_bwd_c3_abs0_det" in fake.launched
    assert not cuda.is_deterministic()


# ------------------------------------------------------------------------------------------------ the run


@pytest.mark.parametrize(
    ("strategy", "settings"),
    [
        (strategies.budget(120, **GROWS), {}),
        (strategies.mcmc(120, **GROWS), {}),
        pytest.param(
            [
                strategies.classic(grad_threshold=1e-5, reset_every=8, **GROWS),
                lambda run: torch.rand(1, generator=run.rng),
            ],
            OPTIONS,
            marks=pytest.mark.slow,
        ),
    ],
    ids=["budget", "mcmc", "classic with options"],
)
def test_a_loop_of_your_own_is_fit(strategy: Any, settings: dict[str, Any], tmp_path: Path) -> None:
    def loss(run: cs.Run, view: cs.View) -> Mapping[str, torch.Tensor]:
        image = run.corrected(run.render(view).image, view)
        return {"photo": cs.image_loss(image, view.image), "size": 0.01 * run.gaussians.get("scales").mean()}

    settings = {"strategy": strategy, "steps": 24, "sh_degree": 1, "sh_degree_interval": 5, **settings}
    scene = _scene()
    fitted = cs.fit(scene, loss=loss, progress=False, **settings)
    run = cs.Run(scene, **settings)
    for view in run.views():
        run.update(loss(run, view))
    assert len(run.gaussians) != len(cs.Run(scene, **settings).gaussians)
    assert _bytes(run.gaussians, tmp_path) == _bytes(fitted, tmp_path)


def test_rules_act_at_the_start_and_after_every_step_but_the_last() -> None:
    seen: list[tuple[str, int, bool]] = []

    def first(run: cs.Run) -> None:
        seen.append(("first", run.step, torch.is_grad_enabled()))

    def second(run: cs.Run) -> None:
        seen.append(("second", run.step, torch.is_grad_enabled()))

    _run(strategy=[first, second], steps=3).train()
    assert seen == [(name, step, False) for step in range(3) for name in ("first", "second")]
    for name in ("budget", "classic", "mcmc"):
        with pytest.raises(TypeError, match=rf"write strategies.{name}\(...\) or '{name}'"):
            _run(strategy=getattr(strategies, name))
    with pytest.raises(TypeError, match=r"<lambda> returned another one instead of acting"):
        _run(strategy=lambda _: first)


@pytest.mark.parametrize("training", ["the usual loss", "a loss of one's own", "none"])
@pytest.mark.parametrize("backend", ["reference", "fused"])
@pytest.mark.usefixtures("kernels")
def test_the_memory_of_a_run_goes_with_it(backend: str, training: str) -> None:
    def loss(run: cs.Run, view: cs.View) -> torch.Tensor:
        return cs.image_loss(run.render(view).image, view.image, ssim=0)

    run = _run(strategy="budget", budget=60, backend=backend)
    if training != "none":
        run.train(loss if training == "a loss of one's own" else None)
    means = weakref.ref(run.gaussians.params["means"])
    gc.collect()
    gc.disable()  # which finds circles, but not when the memory of a GPU runs out
    try:
        del run
        assert means() is None
    finally:
        gc.enable()


@pytest.mark.usefixtures("kernels")
def test_a_set_outlives_its_run_with_all_its_steps() -> None:
    run = _run(backend="fused")
    run.train()
    gaussians, params = run.gaussians, run.gaussians.params
    fused = weakref.ref(run._fused)
    del run
    kept = fused()
    assert kept is not None
    kept.synced = 0  # as if the colours still had steps to take
    del gaussians, kept
    assert params["sh0"].isfinite().all()
    kept = fused()
    assert kept is not None
    assert kept.synced == kept.step


def test_memory_goes_back_when_the_set_changed_its_size(monkeypatch: pytest.MonkeyPatch) -> None:
    given: list[int] = []

    def remove_one(run: cs.Run) -> None:
        if run.step in {2, 5}:
            run.gaussians.prune(torch.arange(len(run.gaussians)) == 0)

    run = _run(strategy=remove_one)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: given.append(run.step))
    run.train()
    assert given == [2, 5]


def test_the_strategy_brings_its_start_values() -> None:
    scene = _scene()
    assert scene.points is not None
    usual, mcmc = _run(scene), _run(scene, strategy="mcmc")
    assert torch.allclose(usual.gaussians.get("opacities"), torch.tensor(0.1))
    assert torch.allclose(mcmc.gaussians.get("opacities"), torch.tensor(0.5))
    assert torch.allclose(mcmc.gaussians.get("scales"), 0.1 * usual.gaussians.get("scales"))
    assert torch.allclose(_run(scene, strategy="mcmc", init_opacity=0.2).gaussians.get("opacities"), torch.tensor(0.2))
    assert len(_run(scene, strategy="budget", budget=20).gaussians) == 20 < len(scene.points)


def test_a_run_trains_a_copy() -> None:
    _, g = synthetic_scene(n_gaussians=60, size=16)
    before = {name: value.detach().clone() for name, value in g.params.items()}
    run = _run(gaussians=g)
    run.train()
    assert run.gaussians is not g
    assert all(torch.equal(g.params[name], value) for name, value in before.items())
    assert not torch.equal(run.gaussians.params["means"], before["means"])
    with pytest.raises(ValueError, match="`extent`"):
        cs.Run(gaussians=g)
    assert cs.Run(gaussians=g, extent=2.0).extent == 2.0


def test_a_run_without_a_scene(tmp_path: Path) -> None:
    scene, g = synthetic_scene(n_gaussians=60, size=16)
    run = cs.Run(gaussians=g, extent=scene.extent(), strategy=None, steps=3)
    for step in range(3):
        run.update(cs.image_loss(run.render(scene[step]).image, scene[step].image))
    assert _bytes(run.gaussians, tmp_path) != _bytes(g, tmp_path)
    with pytest.raises(ValueError, match="without a scene"):
        next(run.views())


def test_update_clears_what_is_left_from_other_work(tmp_path: Path) -> None:
    results = []
    for case in ("plain", "leftovers", "own backward"):
        scale = torch.nn.Parameter(torch.ones(3))
        run = _run(learn=torch.optim.Adam([scale], lr=1e-2))
        for view in run.views():
            if case == "leftovers":
                (run.gaussians.get("means").sum() + scale.sum()).backward()
            loss = cs.image_loss(run.render(view).image * scale, view.image)
            if case == "own backward":
                loss.backward()
                run.update()
            else:
                run.update(loss)
        results.append((_bytes(run.gaussians, tmp_path), scale.tolist()))
    assert results[0] == results[1] == results[2]
    assert results[0][1] != [1, 1, 1]


def test_update_clears_the_options_too(tmp_path: Path) -> None:
    options: dict[str, Any] = {"appearance": AppearanceCorrection(start=0), "pose_opt": PoseRefinement(start=0)}
    plain, other = (_run(steps=3, dropout=0.3, **options) for _ in range(2))
    for run in (plain, other):
        for view in run.views():
            if run is other:
                (3 * photometric(run, view)).backward(retain_graph=True)  # to look at the gradients, for example
            run.update(photometric(run, view))
    assert plain._appearance is not None
    assert torch.equal(plain._appearance.params, other._appearance.params)
    assert torch.equal(plain._pose.params, other._pose.params)
    assert _bytes(plain.gaussians, tmp_path) == _bytes(other.gaussians, tmp_path)


def test_a_term_with_the_name_of_a_penalty_is_added_to_it() -> None:
    def loss(run: cs.Run, view: cs.View) -> dict[str, torch.Tensor]:
        return {"photo": photometric(run, view), "scale_reg": 10 * run.gaussians.get("scales").mean()}

    run = _run(strategy=strategies.mcmc(100), steps=1)
    size = float(run.gaussians.get("scales").mean())
    run.train(loss)
    assert float(run.losses["scale_reg"]) == pytest.approx((10 + 0.01 * EXTENT / run.extent) * size)


def test_a_loop_may_leave_out_views() -> None:
    run = _run(steps=20)
    for view in run.views():
        if view.name == "003.png":  # last in one round and first in the next, there are ten others between
            run.update(photometric(run, view))
    assert run.step == 20


def test_the_run_steps_the_optimiser() -> None:
    run = _run()
    photometric(run, next(run.views())).backward()
    with pytest.raises(RuntimeError, match=r"run.update\(loss\)"):
        run.optimizer.step()
    run.train()
    with pytest.raises(RuntimeError, match="over after its 12 steps"):
        run.update(run.gaussians.get("means").sum())


def test_several_renders_in_a_step_count_as_their_mean() -> None:
    pulls, means = [], []
    for renders in (1, 3):
        run = _run()
        measured = run.collect()
        view = next(run.views())
        run.update(torch.stack([photometric(run, view) for _ in range(renders)]).mean())
        assert int(measured.seen.max()) == renders
        pulls.append(measured.mean())
        means.append(run.gaussians.get("means").detach())
    assert float(pulls[0].max()) > 0
    assert torch.allclose(*pulls, rtol=1e-4)
    assert torch.allclose(*means, atol=1e-6)


def test_a_set_that_changes_after_the_render_is_an_error() -> None:
    run = _run()
    loss = photometric(run, next(run.views()))
    with torch.no_grad():
        run.gaussians.prune(run.gaussians.get("opacities") > 1)  # and then another change
        run.gaussians.remap(torch.arange(len(run.gaussians)))
    with pytest.raises(RuntimeError, match=r"changed between run.render and run.update"):
        run.update(loss)
    run.update(photometric(run, next(run.views())))  # a new render is right again
    assert run.step == 1


def test_a_look_at_the_scene_changes_nothing(tmp_path: Path) -> None:
    scene = _scene()
    settings: dict[str, Any] = {"strategy": strategies.budget(120, **GROWS), "steps": 24} | OPTIONS
    plain, watched = _run(scene, **settings), _run(scene, **settings)
    plain.train()
    for view in watched.views():
        with torch.no_grad():
            watched.render(scene[0], depth=True)
        loss = photometric(watched, view)
        with torch.no_grad():
            watched.render(scene[1], extras={"means": watched.gaussians.get("means")})
        watched.update(loss)
    assert _bytes(plain.gaussians, tmp_path) == _bytes(watched.gaussians, tmp_path)


def test_a_look_at_the_scene_keeps_the_fused_tier(kernels: FakeKernels) -> None:
    run = _fused()
    for view in run.views():
        loss = photometric(run, view)
        with torch.no_grad():
            assert run.render(view, depth=True).depth is not None
            assert not run.render(view).image.requires_grad
        run.update(loss)
    assert run.backend == "fused"
    assert sum(name.startswith("cs_projection_geometry_adam") for name in kernels.launched) == 12


def test_a_strategy_that_would_see_nothing_is_an_error() -> None:
    def loss(run: cs.Run, view: cs.View) -> torch.Tensor:
        return cs.image_loss(cs.render(run.gaussians, view).image, view.image)

    cs.fit(_scene(), loss=loss, strategy=None, steps=2, progress=False)
    with pytest.raises(RuntimeError, match=r"instead of camelsplat.render, or strategy=None"):
        cs.fit(_scene(), loss=loss, strategy=strategies.classic(start=0), steps=2, progress=False)


def test_rows_of_your_own_and_a_strategy_do_not_go_together() -> None:
    def loss(run: cs.Run, view: cs.View) -> torch.Tensor:
        names = ("means", "quats", "scales", "opacities")
        half: dict[str, Any] = {name: run.gaussians.get(name)[::2] for name in names}
        return cs.image_loss(run.render(view, **half, colors=half["means"].abs()).image, view.image)

    run = _run(steps=2)
    run.train(loss)
    with pytest.raises(ValueError, match="your own were rendered"):
        _run(steps=2, strategy=strategies.classic(start=0)).train(loss)


# -------------------------------------------------------------------------------------------- the backend


def _of_the_image(run: cs.Run, view: cs.View, change: Any) -> Any:
    return change(run.render(view).image)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda _: None, "returned nothing: it has to end with `return`"),
        (lambda _: 1.0, "one number, .*'loss' is float"),
        (lambda image: image, r"one number, .*'loss' is of shape \[16, 16, 3\]"),
        (lambda image: {"a": image.mean(), "b": image.mean(-1)}, r"'b' is of shape \[16, 16\]"),
        (lambda image: image.detach().mean(), "the loss has no gradient: it was detached"),
        (lambda _: {}, "the loss has no gradient"),
    ],
    ids=["None", "float", "image", "term", "detached", "no terms"],
)
def test_a_loss_is_one_number_with_a_gradient(change: Any, message: str) -> None:
    for strategy in (None, strategies.mcmc(100)):  # the terms of a strategy are not enough
        with pytest.raises(ValueError, match=message):
            _run(strategy=strategy).train(lambda run, view: _of_the_image(run, view, change))
    run = _run()
    run.train(lambda run, view: _of_the_image(run, view, lambda image: {"a": image.mean(), "b": torch.ones(1).sum()}))
    assert float(run.losses["b"]) == 1.0  # a term to look at may be a constant


@pytest.mark.parametrize("strategy", [None, strategies.mcmc(100), strategies.classic(start=0)])
def test_a_step_that_would_move_nothing_is_an_error(strategy: Any) -> None:
    run = _run(strategy=strategy)
    photometric(run, next(run.views()))
    with pytest.raises(RuntimeError, match=r"call run.update\(loss\), or loss.backward\(\) before run.update\(\)"):
        run.update()
    if strategy is None:
        forgotten = torch.ones((), requires_grad=True)  # its optimiser is not in `learn`
        with pytest.raises(RuntimeError, match="or anything in `learn`"):
            run.update(forgotten * 2)
        run = _run(learn=torch.optim.Adam([forgotten]))
        run.update(forgotten * 2)
    assert run.step == int(strategy is None)


def test_values_that_are_not_finite_end_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def loss(run: cs.Run, view: cs.View, rows: int = 3) -> torch.Tensor:
        still = run.gaussians.get("means") - run.gaussians.get("means").detach()
        return photometric(run, view) + (still[:rows].square().sum(-1).sqrt().sum() if run.step == 1 else 0.0)

    run = _run()
    with pytest.raises(FloatingPointError, match=r"means of 3 Gaussians are not finite after 12 steps: .*root of 0"):
        run.train(loss)
    monkeypatch.setattr("camelsplat.train.run.PROGRESS", 4)  # at the steps that print progress, printed or not
    with pytest.raises(FloatingPointError, match="after 4 steps"):
        _run().train(loss)
    with pytest.raises(FloatingPointError, match="means of 60 Gaussians are not finite after 2 steps"):
        _run().train(lambda run, view: loss(run, view, 60))  # nothing is left to draw: at once


def test_a_rule_that_removes_everything_is_named() -> None:
    def tidy_up(run: cs.Run) -> None:
        run.gaussians.prune(run.gaussians.get("opacities") < (1 if run.step == 2 else 0))

    with pytest.raises(ValueError, match="the rule tidy_up would remove every Gaussian, after 2 steps"):
        _run(strategy=tidy_up).train()
    with pytest.raises(ValueError, match="the rule DefaultStrategy would remove every Gaussian, after 4 steps"):
        _run(strategy=strategies.classic(**GROWS, prune_opacity=1.0)).train()


def test_photos_are_checked() -> None:
    view = _scene(size=16)[0]
    photo = view.image
    assert photo is not None
    for wrong in (photo.permute(2, 0, 1), photo[:8], (photo * 255).byte(), photo[..., :1]):
        with pytest.raises(ValueError, match=r"this View is \[16, 16, 3\], height first, as floats .*; got torch"):
            dataclasses.replace(view, image=wrong)
    run = _run(steps=2)
    bright = dataclasses.replace(view, image=photo * 255, name="bright.png")
    with pytest.raises(ValueError, match=r"photo 'bright.png' goes from 0 to \d+.*: it has to be in \[0, 1\]"):
        run.update(photometric(run, bright))
    run.update(photometric(run, view))
    run.update(photometric(run, bright))  # looked at once: later it would cost


def test_a_run_changes_the_tier_once_and_keeps_the_moments(
    kernels: FakeKernels, caplog: pytest.LogCaptureFixture
) -> None:
    asked = []

    def loss(run: cs.Run, view: cs.View) -> torch.Tensor:
        asked.append((run.step, view.name))
        value = photometric(run, view)
        return value if run.step < 5 else value + run.gaussians.get("sh0").square().mean()

    run = _fused()
    run.train(loss, until=5)
    params = run.gaussians.params  # reading applies the updates that the fused tier has postponed
    before = {name: {k: v.clone() for k, v in run.optimizer.state[p].items()} for name, p in params.items()}
    assert (run.backend, run.backend_reason, caplog.records) == ("fused", None, [])
    with torch.no_grad():
        run._leave_fused("a test")
    for name, state in before.items():
        assert state["step"] == 5
        assert all(torch.equal(value, run.optimizer.state[params[name]][k]) for k, value in state.items()), name
    run = _fused()
    caplog.clear()
    asked.clear()
    run.train(loss)
    assert (run.backend, run.backend_reason) == ("cuda", "a gradient on sh0")
    assert [r.getMessage() for r in caplog.records] == [
        "cuda tier from step 5 on, which is slower: the fused one cannot train with a gradient on sh0"
    ]
    assert [step for step, _ in asked] == [0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11]  # that step again
    assert asked[5] == asked[6]  # with the same photo
    assert float(run.optimizer.state[run.gaussians.params["sh0"]]["step"]) == 12
    assert "cs_raster_bwd_c3_abs0" in kernels.launched


def test_an_attribute_added_to_a_run_that_has_begun_is_trained(kernels: FakeKernels) -> None:  # noqa: ARG001
    def loss(run: cs.Run, view: cs.View) -> torch.Tensor:
        wanted = run.step >= 4 and "tag" in run.gaussians.params
        return photometric(run, view) + ((run.gaussians.get("tag") - 1).square().mean() if wanted else 0.0)

    for trained in (False, True):  # does the run stay on the fused tier to its end?
        run = _fused(steps=8 if trained else 4)
        run.gaussians.add("tag", torch.zeros(len(run.gaussians), 2), lr=0.1)
        run.train(loss)
        assert run.backend == ("cuda" if trained else "fused")
        assert bool(run._release().get("tag").all()) == trained


def test_a_step_that_is_repeated_on_the_other_tier_has_one_gradient(kernels: FakeKernels) -> None:  # noqa: ARG001
    def loss(run: cs.Run, view: cs.View) -> torch.Tensor:
        return photometric(run, view) + (run.gaussians.get("sh0").square().mean() if run.step == 2 else 0.0)

    changed = _fused(appearance=AppearanceCorrection(start=0), steps=4)
    plain = _run(appearance=AppearanceCorrection(start=0), steps=4, backend="cuda")
    for run in (changed, plain):
        run.train(loss)
    assert changed.backend == "cuda"
    assert torch.equal(changed._appearance._v, plain._appearance._v)  # the stand-ins draw the same for both


def test_a_render_that_the_fused_tier_lacks_moves_the_run(kernels: FakeKernels) -> None:  # noqa: ARG001
    run = _fused()
    for view in run.views():
        more = {"extras": {"wide": run.gaussians.get("means").repeat(1, 2)}} if run.step >= 5 else {}
        out = run.render(view, depth=True, **more)  # nothing has to be repeated: this was the first of the step
        assert out.depth is not None
        assert (run.step < 5) == (run.backend == "fused")
        run.update(cs.image_loss(out.image, view.image))
    assert run.backend_reason == "more than 8 channels in one render (10)"


@pytest.mark.parametrize("name", ["means2d", "depths"])
def test_a_loss_on_values_per_gaussian_of_a_render_moves_the_run(kernels: FakeKernels, name: str) -> None:  # noqa: ARG001
    """The fused tier returns them, but takes no gradient for them: it may not drop the term without a word."""

    def loss(run: cs.Run, view: cs.View) -> torch.Tensor:
        out = run.render(view)
        return cs.image_loss(out.image, view.image) + 0.1 * getattr(out, name)[out.radii > 0].square().mean()

    run = _fused()
    run.train(loss)
    assert run.backend_reason == f"a loss on `{name}` of a render"
    with pytest.raises(NeedsCuda, match=name):
        cs.fit(_scene(), loss=loss, backend="fused", strategy=None, steps=2)


@pytest.mark.parametrize("what", ["sh0", "two renders", "backward", "no render"])
def test_a_loop_of_your_own_is_told_what_to_do(kernels: FakeKernels, what: str) -> None:  # noqa: ARG001
    run = _fused()
    view = next(run.views())
    loss = photometric(run, view)
    if what == "sh0":
        loss = loss + run.gaussians.get("sh0").sum()
    if what == "two renders":
        loss = (loss + photometric(run, view)) / 2
    if what == "no render":
        loss = cs.image_loss(cs.render(run.gaussians, view, backend="cuda").image, view.image)
    if what == "backward":
        loss.backward()
    with pytest.raises(NeedsCuda, match=r'backend="cuda".*torch.no_grad\(\)'):
        run.update(None if what == "backward" else loss)
    assert run.step == 0


@pytest.mark.parametrize("option", [AppearanceCorrection(start=2), "bilateral"])
def test_colours_per_photo_stay_on_the_fused_tier(kernels: FakeKernels, option: Any) -> None:  # noqa: ARG001
    run = _fused(appearance=option)
    run.train()
    assert (run.step, run.backend) == (12, "fused"), run.backend_reason


def test_fused_by_name_never_changes(kernels: FakeKernels) -> None:  # noqa: ARG001
    with pytest.raises(NeedsCuda, match="absgrad"):
        cs.fit(
            _scene(),
            loss=lambda run, view: run.render(view, absgrad=True).image.mean(),
            backend="fused",
            strategy=None,
            steps=2,
        )
    with pytest.raises(NeedsCuda, match="Mip-Splatting"):
        _run(backend="fused", mip=True)


# --------------------------------------------------------------------------- the built-in options and a loss


def test_what_changes_the_camera_or_the_photo_is_in_the_view() -> None:
    scene = _scene(size=48)
    run = _run(scene, pose_opt=PoseRefinement(start=2), resolution_schedule=2.0, resolution_until=6)
    sizes = []
    for view in run.views():
        assert view.name in scene.names  # known by its name, there is no index
        assert not hasattr(view, "index")
        out = run.render(view)
        assert view.image is not None
        assert view.image.shape == out.image.shape
        sizes.append(view.width)
        run.update(cs.image_loss(out.image, view.image))
    assert sizes[0] < 48 == sizes[-1]
    assert not torch.equal(run.scene.viewmats, scene.viewmats)
    assert run.scene[0].name == scene[0].name


def test_the_colour_correction_is_a_line_of_the_loss() -> None:
    run = _run()
    image = run.render(run.scene[0]).image
    assert run.corrected(image, run.scene[0]) is image  # nothing is switched on
    with pytest.raises(RuntimeError, match=r"run.corrected\(out.image, view\)"):
        _run(appearance="affine").train(lambda run, view: cs.image_loss(run.render(view).image, view.image))
    run = _run(appearance=AppearanceCorrection(start=2))  # `"affine"` begins at step 1000
    run.train()
    photo = run.scene[0]
    with torch.no_grad():
        image = run.render(photo).image
        assert not torch.equal(run.corrected(image, photo), image)  # a look at a photo is corrected too
        assert run.corrected(image, dataclasses.replace(photo, name="another")) is image


def test_options_and_values_of_your_own() -> None:
    """Dropout hides by the opacity and the Mip filter widens the scales: with other ones they would do nothing."""
    for name, option in (("opacities", "dropout"), ("scales", "mip")):
        run = _run(None, **{option: 0.5 if option == "dropout" else True})
        values = run.gaussians.get(name)
        with pytest.raises(ValueError, match="dropout" if name == "opacities" else "3D filter"):
            run.render(run.scene[0], **{name: values})
    run = _run(dropout=0.5)
    opacities = run.gaussians.get("opacities").detach()
    run.render(run.scene[0])
    assert torch.equal(run.gaussians.get("opacities"), opacities)  # never the hidden ones


# ------------------------------------------------------------------------------------------- settings, saving


def test_the_public_names() -> None:
    """What 0.1 promises; a name goes in or out by a decision, not by an import."""
    names = "Gaussians Run Scene View evaluate fit from_points image_loss load load_scene render save"
    promised = {*names.split(), "compat", "strategies"}
    assert set(cs.__all__) == promised
    assert cs.compat.gsplat.rasterization is not cs.compat.original.GaussianRasterizer  # there without another import


def test_one_list_of_settings() -> None:
    assert set(Settings.__annotations__) | {"steps", "seed", "backend"} == {
        f.name for f in dataclasses.fields(TrainConfig)
    }
    resolved = {f.name: set(str(f.type).split(" | ")) for f in dataclasses.fields(TrainConfig)}
    objects = {
        "AppearanceCorrection",
        "BilateralGrid",
        "Dropout",
        "Mip3DFilter",
        "PoseRefinement",
        "ResolutionSchedule",
    }
    for name, hint in Settings.__annotations__.items():
        assert f"\n    {name}: " in inspect.cleandoc(Settings.__doc__ or "")
        assert resolved[name] - objects == set(hint.__forward_arg__.split(" | ")), name
    with pytest.raises(TypeError, match=r"no setting 'sh_degre'; did you mean 'sh_degree'"):
        cs.fit(_scene(), sh_degre=2)
    with pytest.raises(TypeError, match=r"strategy=strategies.classic\(grad_threshold=...\)"):
        cs.fit(_scene(), grad_threshold=1e-4)
    with pytest.raises(TypeError, match=r"train, test = scene.split\(\)"):
        cs.fit(_scene().split())  # ty: ignore[invalid-argument-type]


def test_a_budget_that_nothing_reads_is_an_error() -> None:
    for strategy in ("classic", None, strategies.budget(10)):
        with pytest.raises(ValueError, match="does not read it"):
            _run(strategy=strategy, budget=1000)
    for strategy, budget in (("budget", 0), (strategies.mcmc(0), None)):
        with pytest.raises(ValueError, match="1 or more, not 0"):
            _run(strategy=strategy, budget=budget)
    with pytest.raises(ValueError, match=r"unknown strategy 'fast'; available: \['budget', 'classic', 'mcmc'\]"):
        _run(strategy="fast")


def test_a_checkpoint_is_not_a_scene(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"camelsplat.save\(run.gaussians, 'x.ply'\)"):
        _run().save("x.ply")
    with pytest.raises(RuntimeError, match="would never end"):
        for _ in _run(steps=3).views():
            pass
    run, other = _run(), _run(steps=12, strategy=lambda _: None)
    run.save(tmp_path / "c.pt")
    with pytest.raises(ValueError, match="another run: its rules: 0, here: 1"):
        other.load(tmp_path / "c.pt")


def test_progress(capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    cs.fit(_scene(), strategy=None, steps=2, sh_degree=1)
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("step      2  loss 0.")
    assert err.count("\n") == 1
    steps: list[int] = []
    cs.fit(_scene(), strategy=None, steps=2, sh_degree=1, progress=lambda run: steps.append(run.step))
    cs.fit(_scene(), strategy=None, steps=2, sh_degree=1, progress=False)
    assert steps == [1, 2]
    assert capsys.readouterr().err == ""

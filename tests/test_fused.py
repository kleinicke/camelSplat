"""The fused tier: launch code against the C prototypes (no GPU), and its steps against the composable tier (GPU)."""

from __future__ import annotations

import math
from pathlib import Path  # noqa: TC003 (pytest resolves the annotation of tmp_path)
from typing import TYPE_CHECKING, Any

import pytest
import torch

from camelsplat.data.synthetic import synthetic_scene
from camelsplat.eval.metrics import ssim
from camelsplat.ops import cuda
from camelsplat.ops.reference import covariance_3d
from camelsplat.render import render
from camelsplat.scene.gaussians import from_points
from camelsplat.train import loss
from camelsplat.train.fused import FusedStep, lazy_tables
from camelsplat.train.mcmc import MCMCStrategy
from camelsplat.train.run import NeedsCuda, Run, photometric
from camelsplat.train.settings import EXTENT
from camelsplat.train.strategy import DefaultStrategy
from fakes import FakeKernels
from host_kernels import HostKernels

if TYPE_CHECKING:
    from camelsplat.data.view import View
    from camelsplat.train.run import Loss

FORWARD = ["cs_projection_act_fwd", "cs_sh_colors_lazy_fwd_d{d}_bf16", "cs_intersect_emit_tiles_i16"]
FORWARD += ["cs_raster_fwd_c3_t16"]
BACKWARD = ["cs_ssim_l1_fwd", "cs_ssim_l1_bwd", "cs_raster_bwd_c3_abs0", "cs_sh_colors_lazy_bwd_adam_d{d}_bf16"]
BACKWARD += ["cs_projection_geometry_adam"]
CATCH_UP = ["cs_sh_lazy_catchup_bf16"] * 2


def _fakes(monkeypatch: pytest.MonkeyPatch, fake: FakeKernels | None = None) -> FakeKernels:
    fake = fake or FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    monkeypatch.setattr(loss, "on_kernels", lambda _image: True)
    return fake


def _step_names(degree: int) -> list[str]:
    return [name.format(d=degree) for name in FORWARD + BACKWARD]


def _run(
    device: str = "cpu", backend: str = "fused", strategy: Any = None, sh_degree_interval: int = 2, **settings: Any
) -> Run:
    scene, _ = synthetic_scene(n_gaussians=60, n_views=8, size=32)
    settings |= {"sh_degree": 2, "sh_degree_interval": sh_degree_interval, "device": device}
    return Run(scene, strategy=strategy, steps=60, backend=backend, **settings)


def _step(run: Run, loss: Loss | None = None, steps: int = 1) -> float:
    run.train(loss, until=run.step + steps)
    return float(torch.stack(list(run.losses.values())).sum())


# ----------------------------------------------------------------------------------------------- no GPU


def test_lazy_tables() -> None:
    tables = lazy_tables((2.5e-3, 0.9, 0.999, 1e-15), (1.25e-4, 0.8, 0.99, 1e-15), 16)
    assert tables.shape == (4, 16)
    assert tables.dtype == torch.float32
    assert bool((tables[:, 0] == 0).all())
    assert float(tables[0, 3]) == pytest.approx(2.5e-3 / (1 - 0.9**3))
    assert float(tables[1, 3]) == pytest.approx(math.sqrt(1 - 0.999**3))
    assert float(tables[2, 7]) == pytest.approx(1.25e-4 / (1 - 0.8**7))
    assert float(tables[3, 7]) == pytest.approx(math.sqrt(1 - 0.99**7))


def test_step_launches_match_the_prototypes(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fakes(monkeypatch)
    run = _run()
    means, sh0 = (run.gaussians.params[k].detach().clone() for k in ("means", "sh0"))
    outs = []

    def watched(run: Run, view: View) -> torch.Tensor:
        outs.append(run.render(view))
        return loss.image_loss(outs[-1].image, view.image)

    assert _step(run, watched) == pytest.approx(0.8 * 0.5 + 0.2 * 0.5)
    assert fake.launched == _step_names(0)
    assert outs[0].image.shape == (32, 32, 3)
    assert outs[0].radii.dtype == torch.int64
    assert outs[0].image.is_leaf  # the kernels take its gradient
    assert not torch.equal(run.gaussians.params.raw["means"], means)
    assert not torch.equal(run.gaussians.params.raw["sh0"], sh0)
    for param in run.gaussians.params.raw.values():
        assert float(run.optimizer.state[param]["step"]) == 1
        assert param.grad is None
    fake.launched.clear()
    run.train(until=5)  # the SH degree grows every two steps
    names = [n for n in fake.launched if n.startswith("cs_sh_colors_lazy_fwd")]
    assert names == [f"cs_sh_colors_lazy_fwd_d{d}_bf16" for d in (0, 1, 1, 2)]
    fake.launched.clear()
    assert run._release() is run.gaussians
    assert fake.launched == CATCH_UP  # a run ends with all parameters up to date
    assert not run.gaussians.optimizers


def test_stats_refinement_and_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fakes(monkeypatch)
    strategy = DefaultStrategy(start=1, every=2, stop=5, reset_every=4, grad_threshold=0.5)
    run = _run(strategy=strategy, sh_degree_interval=1000)
    n = len(run.gaussians)
    _step(run)
    assert bool((run.collect().seen == 0).all())  # sums of our own; the strategy has others
    run.collect().stop()
    assert bool((run._collected[0, "grad"].seen == 1).all())  # written by the kernel, asked for by the rule
    fake.launched.clear()
    _step(run)  # refines: every Gaussian has the faked gradient 1 > 0.5
    assert fake.launched == _step_names(0) + CATCH_UP  # outstanding SH steps are applied before rows move
    assert len(run.gaussians) > n
    fake.launched.clear()
    _step(run)
    assert fake.launched == _step_names(0)
    _step(run)  # the opacity reset writes no SH coefficients: nothing to catch up
    assert "cs_sh_lazy_catchup_bf16" in fake.launched  # (the refinement of this step does)
    fake.launched.clear()
    assert run._collected
    _step(run)  # up to `stop`: no refinement, and no statistics from here
    assert fake.launched == _step_names(0)
    assert not run._collected
    fake.launched.clear()
    g = run.gaussians
    g.assign("opacities", torch.full((len(g),), -2.0))
    assert fake.launched == []
    g.assign("sh0", torch.zeros(len(g), 1, 3))
    assert fake.launched == CATCH_UP  # written rows must not receive older steps afterwards


def test_checkpoint_round_trip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _fakes(monkeypatch)
    run = _run()
    run.train(until=3)
    fake.launched.clear()
    run.save(tmp_path / "ckpt.pt")
    assert fake.launched == CATCH_UP
    other = _run()
    other.load(tmp_path / "ckpt.pt")
    assert other._fused is not None
    assert other._fused.step == 3
    fake.launched.clear()
    assert other.gaussians.params["sh0"].shape == (len(other.gaussians), 1, 3)
    assert fake.launched == []  # what was saved is up to date
    _step(other)
    assert float(other.optimizer.state[other.gaussians.params["shN"]]["step"]) == 4


def test_moments_in_16_bits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = _Recording()
    _fakes(monkeypatch, fake)
    run = _run()
    run.train(until=3)
    run.save(tmp_path / "ckpt.pt")
    other = _run()
    other.load(tmp_path / "ckpt.pt")
    _step(other)
    assert len(other.gaussians.params["sh0"])  # reading it replays what was postponed
    assert {name.rsplit("_", 1)[-1] for name in fake.seen if "sh_" in name} == {"bf16"}
    adam = fake.seen["cs_projection_geometry_adam"]
    assert {adam[f"{name}_bf16"] for name in ("means", "quats", "scales", "opac")} == {1}
    keys = {adam[f"{name}_sr_key"] for name in ("means", "quats", "scales", "opac")}
    assert len(keys) == 4
    assert keys.isdisjoint(k + 256 * 4 for k in keys)  # the next step draws other numbers
    assert {state["exp_avg_sq"].dtype for state in other.optimizer.state.values()} == {torch.bfloat16}
    assert other._fused is not None
    other._fused.detach()
    assert {state["exp_avg"].dtype for state in other.optimizer.state.values()} == {torch.float32}


def _terms(*names: str) -> Loss:
    def terms(run: Run, view: View) -> dict[str, torch.Tensor]:
        out, params = run.render(view), run.gaussians.params
        every = {
            "photo": lambda: loss.image_loss(out.image, view.image),
            "image": out.image.mean,
            "alpha": (1 - out.alpha).mean,
            "scales": lambda: params["scales"].exp().mean(),
            "opacities": lambda: params["opacities"].sigmoid().mean(),
            "quats": lambda: params["quats"].square().sum(),
            "means": lambda: params["means"].square().sum(),
            "sh0": lambda: params["sh0"].abs().mean(),
            "constant": lambda: torch.tensor(0.25),
        }
        return {name: every[name]() for name in ("photo", *names)}

    return terms


class _Recording(FakeKernels):
    """Keeps the arguments of the last launch of each kernel, by parameter name."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: dict[str, dict[str, Any]] = {}

    def __call__(self, name: str, *rest: Any, **more: Any) -> None:
        super().__call__(name, *rest, **more)
        self.seen[name] = dict(zip([n for _, n in cuda.prototypes()[name]], rest[3], strict=True))


def test_extra_loss_terms_enter_as_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _Recording()
    _fakes(monkeypatch, fake)
    run = _run()
    n = len(run.gaussians)
    extra = ("image", "alpha", "scales", "opacities", "quats", "means", "constant")
    _step(run, _terms(*extra))
    assert set(run.losses) == {"photo", *extra}
    assert float(run.losses["photo"]) == pytest.approx(0.5)  # the fake kernel's

    raster = fake.seen["cs_raster_bwd_c3_abs0"]
    v_alpha = raster["v_render_alphas"]
    assert v_alpha.shape == (32, 32, 1)
    assert torch.allclose(v_alpha, torch.full_like(v_alpha, -1 / 1024))
    v_image = raster["v_render"]
    assert torch.allclose(v_image, torch.full_like(v_image, 1e-3 + 1 / 3072))  # the fake gradient of the loss is 1e-3

    adam = fake.seen["cs_projection_geometry_adam"]
    for name, shape in (("means", (n, 3)), ("quats", (n, 4)), ("scales", (n, 3)), ("opac", (n,))):
        g2 = adam[f"{name}_g2"]
        assert g2.shape == shape, name
        assert bool(g2.abs().sum() > 0), name

    fake.seen.clear()
    _step(_run())
    assert all(fake.seen["cs_projection_geometry_adam"][f"{k}_g2"] is None for k in ("quats", "scales", "opac"))
    assert not bool(fake.seen["cs_raster_bwd_c3_abs0"]["v_render_alphas"].any())


def test_deterministic_step_uses_the_fixed_point_rasteriser(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _Recording()
    _fakes(monkeypatch, fake)
    _step(_run(deterministic=True))
    assert "cs_raster_bwd_c3_abs0" not in fake.seen
    assert fake.seen["cs_raster_bwd_c3_abs0_det"]["out"].dtype == torch.int64
    v_colors = next(v for k, v in fake.seen.items() if k.startswith("cs_sh_colors_lazy_bwd_adam"))["v_colors"]
    assert v_colors.dtype == torch.float32
    assert torch.equal(
        v_colors[:, :3], torch.full_like(v_colors[:, :3], 2.0**40 / cuda.DET_SCALE)
    )  # the fake writes 2^40
    assert not cuda.is_deterministic()


def test_a_look_at_a_deterministic_run_does_not_change_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading the colours, as `save` and the mean of the last steps do, applies the postponed updates earlier."""
    monkeypatch.setattr(cuda, "launch", HostKernels())
    scene, _ = synthetic_scene(n_gaussians=60, n_views=4, size=16)
    scene.viewmats = scene.viewmats.clone()
    scene.viewmats[:, 0, 3] += torch.tensor([1.5, -1.5, 1.5, -1.5])  # each photo misses a part of the scene
    alone, seen = (
        Run(scene, strategy=None, steps=20, sh_degree=1, backend="fused", deterministic=True, average=0)
        for _ in range(2)
    )
    alone.train()
    seen.train(until=7)
    seen.gaussians.get("sh0")
    seen.train()
    assert _same(alone, seen) == []


def test_a_look_in_inference_mode_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    _fakes(monkeypatch)
    run = _run()
    with torch.inference_mode():
        run.render(synthetic_scene()[0].view(0))
    _step(run)
    assert run._fused is not None
    assert run._fused._last is not None
    assert not run._fused._last.is_inference()


def test_what_the_fused_tier_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _fakes(monkeypatch)
    with pytest.raises(NeedsCuda, match="a gradient on sh0"):
        _step(_run(), _terms("sh0"))
    gaussians = from_points(torch.rand(5, 3), torch.rand(5, 3), sh_degree=0)
    with pytest.raises(ValueError, match="SH degree 1 or higher"):
        FusedStep(gaussians, gaussians.optimizer())
    gaussians = from_points(torch.rand(5, 3), torch.rand(5, 3), sh_degree=1)
    step = FusedStep(gaussians, gaussians.optimizer())
    with pytest.raises(RuntimeError, match="needs a render that forward"):
        step.backward(render(gaussians, synthetic_scene()[0][0], backend="reference"))


# -------------------------------------------------------------------------------------------------- GPU

gpu = pytest.mark.gpu


def _need_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


@gpu
def test_images_in_main_memory_train_the_same() -> None:
    _need_gpu()
    results = []
    for cached in (True, False):
        scene, _ = synthetic_scene()
        run = Run(scene, strategy=None, steps=30, device="cuda", deterministic=True, cache_images=cached)
        run.train()
        results.append(run.gaussians.params["means"].detach())
        assert scene.images[0].is_pinned() != cached
    assert torch.equal(*results)


@gpu
@pytest.mark.parametrize(("height", "width"), [(64, 64), (37, 53), (9, 20)])
@pytest.mark.parametrize("ssim_weight", [0.2, 0.0, 1.0])
def test_l1_ssim_matches_autograd(height: int, width: int, ssim_weight: float) -> None:
    _need_gpu()
    g = torch.Generator().manual_seed(height)
    image = torch.rand(height, width, 3, generator=g).cuda().requires_grad_()
    target = torch.rand(height, width, 3, generator=g).cuda()
    expected = (1 - ssim_weight) * (image - target).abs().mean() + ssim_weight * (1 - ssim(image, target))
    (expected_grad,) = torch.autograd.grad(expected, image)
    value = loss.image_loss(image, target, ssim=ssim_weight)
    assert float(value.detach()) == pytest.approx(float(expected.detach()), rel=1e-5)
    (grad,) = torch.autograd.grad(2 * value, image)
    assert float((grad - 2 * expected_grad).abs().max()) < 2e-3 * float(expected_grad.abs().max())


@gpu
@pytest.mark.usefixtures("exact_moments")
def test_steps_match_the_composable_tier() -> None:
    _need_gpu()
    fused = _run("cuda", "fused", DefaultStrategy(start=10_000), sh_degree_interval=3)  # statistics only
    plain = _run("cuda", "cuda", DefaultStrategy(start=10_000), sh_degree_interval=3)
    losses: tuple[list[float], list[float]] = ([], [])
    for _ in range(12):
        for run, seen in zip((fused, plain), losses, strict=True):
            seen.append(_step(run))
    assert losses[0] == pytest.approx(losses[1], rel=1e-4)
    for name, param in plain.gaussians.params.items():
        got = fused.gaussians.params[name]
        moved = float((param - _run().gaussians.params[name].cuda()).detach().abs().max())
        assert moved > 0, name
        assert float((got - param).detach().abs().max()) < 2e-2 * moved, name
    for name in fused.gaussians.buffers:
        got, expected = fused.gaussians.buffers[name], plain.gaussians.buffers[name]
        assert float(expected.max()) > 0, name
        assert torch.allclose(got, expected, rtol=1e-3, atol=1e-6 * float(expected.max())), name


@gpu
@pytest.mark.usefixtures("exact_moments")
def test_lazy_sh_steps_are_replayed_exactly() -> None:
    """A Gaussian out of view takes its SH steps later; after `sync` it is where eager Adam would have put it."""
    _need_gpu()
    fused, plain = _run("cuda", "fused"), _run("cuda", "cuda")
    for run in (fused, plain):
        with torch.no_grad():
            run.gaussians.params["means"][:10] += 100.0  # out of every view from the start
        run.train(until=5)
        with torch.no_grad():
            run.gaussians.params["means"][:10] -= 100.0
    stale = fused.gaussians.params.raw["shN"][:10].detach().clone()
    for run in (fused, plain):
        run.train(until=10)
    for name in ("sh0", "shN"):
        got, expected = fused.gaussians.params[name], plain.gaussians.params[name]
        assert torch.allclose(got, expected, atol=2e-4), name
    assert not torch.equal(fused.gaussians.params["shN"][:10], stale)


@gpu
def test_moments_in_16_bits_train_the_same_on_average() -> None:
    _need_gpu()
    ends = []
    for moments in (torch.float32, torch.bfloat16, torch.bfloat16):
        run = _run("cuda", "fused", deterministic=True)
        assert run._fused is not None
        run._fused.moments = moments
        start = {name: param.detach().clone() for name, param in run.gaussians.params.items()}
        run.train(until=40)
        ends.append({name: run.gaussians.params[name].detach() - value for name, value in start.items()})
    exact, one, two = ends
    for name, moved in exact.items():
        assert torch.equal(one[name], two[name]), name  # the same random numbers in every run
        off = one[name] - moved
        assert 0 < float(off.norm()) < 0.05 * float(moved.norm()), name
        assert float(off.mean().abs()) < 0.01 * float(moved.abs().mean()), name


@gpu
@pytest.mark.slow
def test_training_with_densification(tmp_path: Path) -> None:
    _need_gpu()
    plain, run, other = (_densifying(backend, deterministic=False) for backend in ("cuda", "fused", "fused"))
    n = len(run.gaussians)
    expected = [_step(plain) for _ in range(150)]
    losses = [_step(run) for _ in range(100)]
    assert len(run.gaussians) != n
    run.save(tmp_path / "ckpt.pt")
    other.load(tmp_path / "ckpt.pt")
    losses += [_step(run) for _ in range(50)]
    resumed = [_step(other) for _ in range(50)]
    assert all(math.isfinite(x) for x in losses)
    # Clone, split, prune and the opacity resets (at 60 and 120) happen in both tiers; the runs drift apart in
    # rounding, so they are compared as a whole: where the loss is before the first reset and at the end.
    assert sum(losses[50:60]) < sum(losses[:10])
    assert sum(losses[50:60]) == pytest.approx(sum(expected[50:60]), rel=0.05)
    assert sum(losses[-10:]) == pytest.approx(sum(expected[-10:]), rel=0.1)
    assert len(run.gaussians) == pytest.approx(len(plain.gaussians), rel=0.1)
    # A checkpoint continues the same run, up to the rounding of the atomic sums in the backward pass (two runs
    # of either tier differ by as much; bit-identical runs need the deterministic mode).
    assert len(other.gaussians) == pytest.approx(len(run.gaussians), rel=0.02)
    assert sum(resumed[-10:]) == pytest.approx(sum(losses[-10:]), rel=0.02)


@gpu
@pytest.mark.usefixtures("exact_moments")
def test_extra_loss_terms_match_the_composable_tier() -> None:
    """Terms on the image, the opacity image and the geometry attributes: the kernels' gradient inputs."""
    _need_gpu()
    terms = _terms("image", "alpha", "scales", "opacities", "quats", "means")
    fused, plain, bare = _run("cuda", "fused"), _run("cuda", "cuda"), _run("cuda", "fused")
    losses: tuple[list[float], list[float]] = ([], [])
    for _ in range(12):
        _step(bare)
        for run, seen in zip((fused, plain), losses, strict=True):
            seen.append(_step(run, terms))
    assert losses[0] == pytest.approx(losses[1], rel=1e-4)
    for name, param in plain.gaussians.params.items():
        got = fused.gaussians.params[name]
        moved = float((param - _run().gaussians.params[name].cuda()).detach().abs().max())
        assert float((got - param).detach().abs().max()) < 2e-2 * moved, name
    for name in ("means", "quats", "scales", "opacities"):  # and the terms did change the result
        assert not torch.allclose(fused.gaussians.params[name], bare.gaussians.params[name], atol=1e-4), name


@gpu
@pytest.mark.usefixtures("exact_moments")
def test_a_run_changes_the_tier_in_the_middle(caplog: pytest.LogCaptureFixture) -> None:
    """It ends like a run that was on the cuda tier from the start, up to rounding: the moments came along."""
    _need_gpu()

    def terms(run: Run, view: View) -> torch.Tensor:
        value = photometric(run, view)
        return value if run.step < 10 else value + 0.1 * run.gaussians.get("sh0").abs().mean()

    changed, plain = _run("cuda", "auto"), _run("cuda", "cuda")
    losses = [[_step(run, terms) for _ in range(20)] for run in (changed, plain)]
    assert (changed.backend, changed.backend_reason) == ("cuda", "a gradient on sh0")
    assert "from step 10 on" in caplog.text
    caplog.clear()
    assert _run("cuda", "auto", pose_opt=True).backend == "cuda"  # known before the first step, and said as loudly
    assert [m for m in caplog.messages if "slower" in m and "pose_opt" in m]
    assert losses[0] == pytest.approx(losses[1], rel=1e-3)
    for name, param in plain.gaussians.params.items():
        moved = float((param - _run().gaussians.params[name].cuda()).detach().abs().max())
        assert float((changed.gaussians.params[name] - param).detach().abs().max()) < 5e-2 * moved, name


@gpu
def test_a_look_at_the_scene_leaves_the_run_as_it_is() -> None:
    _need_gpu()
    runs = _densifying("auto"), _densifying("auto")
    for step in range(1, 70):
        for run in runs:
            _step(run)
        if step % 7 == 0:
            with torch.no_grad():
                view = runs[0].scene[step % 5]
                runs[0].render(view)
                assert runs[0].render(view, depth=True).depth is not None
    assert runs[0].backend == "fused"
    assert _same(*runs) == []


def _philox(counter: list[int], key: list[int]) -> list[int]:
    """Philox 4x32-10 (Salmon et al. 2011) on plain integers."""
    word = 0xFFFFFFFF
    c, (k0, k1) = counter, key
    for _ in range(10):
        a, b = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [(b >> 32) ^ c[1] ^ k0, b & word, (a >> 32) ^ c[3] ^ k1, a & word]
        k0, k1 = (k0 + 0x9E3779B9) & word, (k1 + 0xBB67AE85) & word
    return c


def test_philox_known_answer() -> None:
    assert _philox([0] * 4, [0] * 2) == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]  # the authors' test vector


@gpu
def test_mcmc_noise_matches_the_formula() -> None:
    _need_gpu()
    strategy = MCMCStrategy(noise_lr=2.0e3)
    run = _run("cuda", "fused", seed=(5 << 32) + 7)
    run.step = 12  # after step 11
    g = run.gaussians
    g.params["opacities"].data.copy_(torch.linspace(-8, 2, len(g)))
    g.params["scales"].data.add_(torch.rand_like(g.params["scales"]))
    g.params["quats"].data.copy_(torch.randn_like(g.params["quats"]))
    before = g.params["means"].detach().double().cpu()
    lr = next(group["lr"] for group in run.optimizer.param_groups if group["name"] == "means")
    noise = torch.empty(len(g), 3, dtype=torch.float64)
    for i in range(len(g)):
        a, b, c, d = (w >> 8 for w in _philox([i, 11, 0, 0], [7, 5]))
        r, s = (math.sqrt(-2 * math.log((w + 1) / 2**24)) for w in (a, c))
        noise[i] = torch.tensor(
            [r * math.cos(math.tau * b / 2**24), r * math.sin(math.tau * b / 2**24), s * math.cos(math.tau * d / 2**24)]
        )
    covars = covariance_3d(g.get("scales").double(), g.params["quats"].double()).detach().cpu()
    gate = torch.sigmoid(100 * (strategy.min_opacity - g.get("opacities").detach().double().cpu()))
    moved = (covars @ noise[..., None])[..., 0] * (gate * lr * strategy.noise_lr * (EXTENT / run.extent) ** 2)[:, None]
    with torch.no_grad():
        strategy.perturb(run)
    after = g.params["means"].detach().double().cpu()
    assert float(moved.abs().max()) > 1e-2
    assert torch.allclose(after, before + moved, atol=1e-5 * float(moved.abs().max()) + 1e-6)


def _densifying(backend: str, *, deterministic: bool = True) -> Run:
    scene, _ = synthetic_scene()
    strategy = DefaultStrategy(start=39, every=20, reset_every=60, grad_threshold=5e-5)
    settings: dict[str, Any] = {"device": "cuda", "sh_degree_interval": 50, "deterministic": deterministic}
    return Run(scene, strategy=strategy, steps=150, backend=backend, **settings)


@gpu
def test_mcmc_runs_repeat_bit_for_bit() -> None:
    _need_gpu()
    runs = []
    for _ in range(2):
        strategy = MCMCStrategy(budget=4000, start=9, every=10, growth=0.2)
        runs.append(Run(synthetic_scene()[0], strategy=strategy, steps=60, device="cuda", deterministic=True))
        runs[-1].train()
    assert runs[0].scene.points is not None
    assert len(runs[0].gaussians) > 2 * len(runs[0].scene.points)  # five rounds of 20 %
    assert _same(*runs) == []


def _same(a: Run, b: Run) -> list[str]:
    """Names of the parameters and buffers that differ in any bit."""
    pairs = [(a.gaussians.params, b.gaussians.params), (a.gaussians.buffers, b.gaussians.buffers)]
    return [k for x, y in pairs for k in x if x[k].shape != y[k].shape or not torch.equal(x[k], y[k])]


@gpu
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["fused", "cuda"])
def test_deterministic_runs_are_bit_identical(backend: str, tmp_path: Path) -> None:
    _need_gpu()
    first, second = _densifying(backend), _densifying(backend)
    n = len(first.gaussians)
    first.train(until=100)
    second.train(until=100)
    assert len(first.gaussians) != n
    assert _same(first, second) == []

    # A checkpoint continues like the run it was saved from, and like one that never did: `save` brings the lazy SH
    # steps up to date, with the same operations that they take later otherwise.
    first.train(until=113)
    first.save(tmp_path / "ckpt.pt")
    resumed = _densifying(backend)
    resumed.load(tmp_path / "ckpt.pt")
    for run in (first, second, resumed):
        run.train()
    assert _same(first, resumed) == []
    assert _same(first, second) == []

    # And the fixed-point sums are the float sums up to rounding. Adam turns a rounding difference in a near-zero
    # gradient into a full step, so single values may differ by a few learning rates; on average they agree.
    usual = _densifying(backend, deterministic=False)
    usual.train(until=30)
    exact = _densifying(backend)
    exact.train(until=30)
    for name, param in usual.gaussians.params.items():
        assert float((exact.gaussians.params[name] - param).detach().abs().mean()) < 5e-3, name

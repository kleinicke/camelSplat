"""The gsplat-shaped entry point against camelSplat's own render."""

import gc
import weakref
from enum import Enum
from typing import Any

import pytest
import torch
from torch import Tensor

from camelsplat.compat.gsplat import rasterization
from camelsplat.ops import cuda
from camelsplat.ops import reference as ref
from fakes import FakeKernels


def _scene(n: int = 40, k: int = 4) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Means, quaternions, scales, opacities, SH coefficients."""
    g = torch.Generator().manual_seed(0)
    return (
        torch.cat([torch.rand(n, 2, generator=g) - 0.5, 2 + torch.rand(n, 1, generator=g)], 1),
        torch.rand(n, 4, generator=g) - 0.5,
        0.05 + 0.15 * torch.rand(n, 3, generator=g),
        0.2 + 0.7 * torch.rand(n, generator=g),
        0.5 * (torch.rand(n, k, 3, generator=g) - 0.5),
    )


def _cameras(size: int = 24) -> tuple[Tensor, Tensor]:
    K = torch.tensor([[30.0, 0, size / 2], [0, 30.0, size / 2], [0, 0, 1]])
    shifted = torch.eye(4)
    shifted[0, 3] = 0.2
    return torch.stack([torch.eye(4), shifted]), torch.stack([K, K])


def test_matches_the_reference_render() -> None:
    scene, (viewmats, Ks) = _scene(), _cameras()
    backgrounds = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0]])
    colors, alphas, meta = rasterization(
        *scene, viewmats, Ks, 24, 24, sh_degree=1, backgrounds=backgrounds, packed=False
    )
    assert colors.shape == (2, 24, 24, 3)
    assert alphas.shape == (2, 24, 24, 1)
    assert meta["means2d"].shape == (2, 40, 2)
    assert meta["n_cameras"] == 2
    assert {
        "width",
        "height",
        "n_cameras",
        "radii",
        "gaussian_ids",
        "means2d",
    } <= meta.keys()  # what DefaultStrategy reads
    for c in range(2):
        own = ref.render(*scene, viewmats[c], Ks[c], 24, 24, sh_degree=1, background=backgrounds[c])
        assert torch.equal(colors[c], own.image)
        assert torch.equal(alphas[c, ..., 0], own.alpha)


def test_rgb_colours_depth_modes_and_gradients() -> None:
    (means, quats, scales, opacities, sh), (viewmats, Ks) = _scene(k=1), _cameras()
    scene = (means.requires_grad_(), quats, scales, opacities, sh[:, 0].abs())
    both, alphas, meta = rasterization(*scene, viewmats, Ks, 24, 24, render_mode="RGB+ED", packed=False)
    assert both.shape == (2, 24, 24, 4)
    depth, _, _ = rasterization(*scene, viewmats, Ks, 24, 24, render_mode="D")
    assert torch.allclose(both[..., 3:] * alphas.clamp_min(1e-10), depth)
    inside = alphas[..., 0] > 0.5
    assert bool(((both[..., 3][inside] > 2) & (both[..., 3][inside] < 3)).all())
    meta["means2d"].retain_grad()  # what gsplat's DefaultStrategy does before backward()
    both[..., :3].sum().backward()
    assert means.grad is not None
    grad = meta["means2d"].grad
    assert grad is not None
    assert grad.shape == (2, 40, 2)
    assert bool((grad[1].abs().sum(-1) > 0).any())


def test_densification_signals_match_the_trainers() -> None:
    """`means2d.grad` and `.absgrad` equal what camelSplat's own render collects for the same view."""
    (means, quats, scales, opacities, sh), (viewmats, Ks) = _scene(), _cameras()
    target = torch.rand(1, 24, 24, 3, generator=torch.Generator().manual_seed(1))
    colors, _, meta = rasterization(
        means.requires_grad_(), quats, scales, opacities, sh, viewmats[1:], Ks[1:], 24, 24, sh_degree=1, absgrad=True,
        packed=False,
    )  # fmt: skip
    meta["means2d"].retain_grad()
    (colors - target).abs().mean().backward()
    leaf = means.detach().requires_grad_()
    own = ref.render(leaf, quats, scales, opacities, sh, viewmats[1], Ks[1], 24, 24, sh_degree=1, absgrad=True)
    (own.image - target[0]).abs().mean().backward()
    assert own.means2d.grad is not None
    assert own.means2d_abs is not None
    assert torch.allclose(meta["means2d"].grad[0], own.means2d.grad, atol=1e-7)
    assert torch.allclose(meta["means2d"].absgrad[0], own.means2d_abs, atol=1e-7)
    assert bool((own.means2d_abs >= own.means2d.grad.abs() - 1e-7).all())
    assert meta["radii"].shape[:2] == (1, 40)


@pytest.mark.parametrize("packed", [False, True])
def test_a_finished_step_is_freed_at_once(packed: bool) -> None:  # noqa: FBT001
    """Nothing of a step refers to itself: what waits for the garbage collector fills the card within 2000 steps."""
    (means, quats, scales, opacities, sh), (viewmats, Ks) = _scene(), _cameras()
    gc.disable()
    try:
        colors, alphas, meta = rasterization(
            means.requires_grad_(), quats, scales, opacities, sh, viewmats, Ks, 24, 24, sh_degree=1, absgrad=True,
            packed=packed,
        )  # fmt: skip
        meta["means2d"].retain_grad()
        colors.sum().backward()
        assert float(meta["means2d"].absgrad.sum()) > 0
        left = [weakref.ref(t) for t in (colors, meta["means2d"], meta["means2d"].absgrad)]
        del colors, alphas, meta
        assert [r() for r in left] == [None] * 3
    finally:
        gc.enable()


def test_antialiased_matches_the_reference_render() -> None:
    scene, (viewmats, Ks) = _scene(), _cameras()
    colors, _, _ = rasterization(*scene, viewmats, Ks, 24, 24, sh_degree=1, rasterize_mode="antialiased")
    own = ref.render(*scene, viewmats[0], Ks[0], 24, 24, sh_degree=1, antialiased=True)
    assert torch.equal(colors[0], own.image)


def test_any_number_of_channels_and_extra_signals() -> None:
    (means, quats, scales, opacities, _), (viewmats, Ks) = _scene(), _cameras()
    g = torch.Generator().manual_seed(2)
    features, signals = torch.rand(40, 5, generator=g), torch.rand(2, 40, 2, generator=g)  # the latter per camera
    call = (means, quats, scales, opacities, features, viewmats, Ks, 24, 24)
    out, alphas, meta = rasterization(*call, render_mode="RGB+D", extra_signals=signals, backgrounds=torch.ones(2, 5))
    assert out.shape == (2, 24, 24, 6)
    extra = meta["render_extra_signals"]
    assert extra.shape == (2, 24, 24, 2)
    for c in range(2):
        own = ref.render(
            means, quats, scales, opacities, features[:, :3], viewmats[c], Ks[c], 24, 24,
            background=torch.ones(3), extras={"features": features, "signals": signals[c]},
        )  # fmt: skip
        assert own.depth is not None
        assert torch.allclose(out[c, ..., :3], own.image, atol=1e-6)
        assert torch.allclose(out[c, ..., :5], own.extras["features"] + (1 - alphas[c]), atol=1e-6)
        assert torch.allclose(out[c, ..., 5], own.depth, atol=1e-6)  # no background behind the depth ...
        assert torch.allclose(extra[c], own.extras["signals"], atol=1e-6)  # ... nor behind the extra signals
    depth, _, meta = rasterization(*call[:4], None, *call[5:], render_mode="D", extra_signals=signals)
    assert torch.allclose(depth[..., 0], out[..., 5], atol=1e-6)
    assert torch.allclose(meta["render_extra_signals"], extra, atol=1e-6)
    with pytest.raises(ValueError, match="needs colors"):
        rasterization(*call[:4], None, *call[5:])
    with pytest.raises(ValueError, match="sh_degree=3 needs 16 SH coefficients per Gaussian; colors has 4"):
        rasterization(*call[:4], torch.zeros(len(call[0]), 4, 3), *call[5:], sh_degree=3)


def test_a_batch_of_scenes() -> None:
    scenes = [_scene(), tuple(t.flip(0) for t in _scene(k=9)[:4])]
    means, quats, scales, opacities = (torch.stack([a, b]) for a, b in zip(scenes[0][:4], scenes[1], strict=True))
    colors = torch.rand(2, 40, 3, generator=torch.Generator().manual_seed(3))
    viewmats, Ks = (torch.stack([t, t.flip(0)]) for t in _cameras())
    means.requires_grad_()
    out, alphas, meta = rasterization(
        means, quats, scales, opacities, colors, viewmats, Ks, 24, 24, packed=False, absgrad=True
    )
    assert out.shape == (2, 2, 24, 24, 3)
    assert alphas.shape == (2, 2, 24, 24, 1)
    assert meta["means2d"].shape == (2, 2, 40, 2)
    assert meta["radii"].shape[:3] == (2, 2, 40)
    assert (meta["n_batches"], meta["n_cameras"]) == (2, 2)
    meta["means2d"].retain_grad()
    out[1, 0].sum().backward()
    assert means.grad is not None
    assert bool((means.grad[0] == 0).all())
    assert bool((means.grad[1] != 0).any())
    absgrad, grad = meta["means2d"].absgrad, meta["means2d"].grad
    assert bool((absgrad[1, 0] >= grad[1, 0].abs() - 1e-6).all())
    assert [bool((absgrad[b, c] != 0).any()) for b in range(2) for c in range(2)] == [False, False, True, False]
    for b in range(2):
        alone, _, _ = rasterization(
            means[b], quats[b], scales[b], opacities[b], colors[b], viewmats[b], Ks[b], 24, 24, backgrounds=None
        )
        assert torch.equal(out[b], alone)
    with pytest.raises(ValueError, match=r"does not fit 2 scene\(s\) with 2 camera\(s\)"):
        rasterization(means, quats, scales, opacities, colors[:1].expand(3, -1, -1), viewmats, Ks, 24, 24)


def test_covariances_and_the_radius_limit() -> None:
    (means, quats, scales, opacities, sh), (viewmats, Ks) = _scene(), _cameras()
    call = (opacities, sh, viewmats, Ks, 24, 24)
    want, _, meta = rasterization(means, quats, scales, *call, sh_degree=1, packed=False)
    covars = ref.covariance_3d(scales, quats)
    got, _, _ = rasterization(means, None, None, *call, sh_degree=1, covars=covars)  # ty: ignore[invalid-argument-type]
    assert torch.equal(got, want)
    limit = float(meta["radii"].median())
    _, _, clipped = rasterization(means, quats, scales, *call, sh_degree=1, radius_clip=limit, packed=False)
    keep = meta["radii"] > limit
    assert 0 < int(keep.sum()) < keep.numel()
    assert torch.equal(clipped["radii"], torch.where(keep, meta["radii"], 0))


def test_packed_output_lists_the_visible_gaussians() -> None:
    """gsplat's default: the same images and gradients, `meta` for the visible Gaussians of all views in one row."""
    scene, (viewmats, Ks) = _scene(), _cameras()
    scene[0][::3, 0] += 4.0  # out of both views
    scene[0][1], scene[2][1] = torch.tensor([-1.0, 0.0, 2.0]), 0.02  # small, in the second view only
    features = torch.rand(40, 2, generator=torch.Generator().manual_seed(4))
    results = []
    for packed in (False, True):
        means = scene[0].clone().requires_grad_()
        out, alphas, meta = rasterization(
            means, *scene[1:], viewmats, Ks, 24, 24, sh_degree=1, packed=packed, render_mode="RGB+ED",
            extra_signals=features, absgrad=True, rasterize_mode="antialiased",
        )  # fmt: skip
        meta["means2d"].retain_grad()
        (out.square().sum() + meta["render_extra_signals"].sum()).backward()
        results.append((out, alphas, meta, means.grad))
    (dense_out, dense_alphas, dense, dense_grad), (out, alphas, meta, grad) = results
    assert grad is not None
    assert dense_grad is not None
    assert torch.allclose(out, dense_out, atol=1e-6)
    assert torch.allclose(alphas, dense_alphas, atol=1e-6)
    assert torch.allclose(meta["render_extra_signals"], dense["render_extra_signals"], atol=1e-6)
    assert torch.allclose(grad, dense_grad, rtol=1e-4, atol=1e-4)
    cameras, ids = (dense["radii"] > 0).all(dim=-1).nonzero().unbind(-1)
    assert len(torch.unique(ids)) < 40
    assert int((cameras == 0).sum()) != int((cameras == 1).sum())
    assert torch.equal(meta["camera_ids"], cameras)
    assert torch.equal(meta["gaussian_ids"], ids)
    assert bool((meta["batch_ids"] == 0).all())
    for name in ("means2d", "radii", "depths", "conics", "opacities"):
        assert torch.equal(meta[name], dense[name][cameras, ids]), name
    for name in ("grad", "absgrad"):
        got, want = getattr(meta["means2d"], name), getattr(dense["means2d"], name)[cameras, ids]
        assert float(want.abs().max()) > 0
        assert torch.allclose(got, want, rtol=1e-4, atol=1e-4), name


def test_coefficients_in_half_precision() -> None:
    (means, quats, scales, opacities, sh), (viewmats, Ks) = _scene(), _cameras()
    half, call = sh.half().requires_grad_(), (viewmats, Ks, 24, 24)
    out, _, _ = rasterization(means, quats, scales, opacities, half, *call, sh_degree=1)
    want, _, _ = rasterization(means, quats, scales, opacities, half.detach().float(), *call, sh_degree=1)
    assert torch.equal(out, want)
    out.sum().backward()
    assert half.grad is not None
    assert half.grad.dtype == torch.float16


@pytest.mark.parametrize("backend", ["reference", "cuda"])
def test_coefficients_as_a_pair(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    monkeypatch.setattr(cuda, "launch", FakeKernels())
    (means, quats, scales, opacities, sh), call = _scene(), (*_cameras(), 24, 24)
    sh0, shN = sh[:, :1].clone().requires_grad_(), sh[:, 1:].clone().requires_grad_()
    out, _, _ = rasterization(means, quats, scales, opacities, (sh0, shN), *call, sh_degree=1, backend=backend)
    want, _, _ = rasterization(means, quats, scales, opacities, sh, *call, sh_degree=1, backend=backend)
    assert torch.equal(out, want)
    out.sum().backward()
    assert sh0.grad is not None
    assert shN.grad is not None
    assert shN.grad.shape == shN.shape
    with pytest.raises(ValueError, match="needs sh_degree"):
        rasterization(means, quats, scales, opacities, (sh0, shN), *call)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("given", ["scales", "covars"])
def test_the_kernel_tier_is_wired(monkeypatch: pytest.MonkeyPatch, given: str, packed: bool) -> None:  # noqa: FBT001
    """Shapes, dtypes and the number of raster passes; the fake kernels do not render."""
    fake = FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    (means, quats, scales, opacities, sh), (viewmats, Ks) = _scene(), _cameras()
    covars = ref.covariance_3d(scales, quats) if given == "covars" else None
    out, _, meta = rasterization(
        means.requires_grad_(), quats, scales, opacities, sh, viewmats, Ks, 24, 24, sh_degree=1, backend="cuda",
        render_mode="RGB+ED", extra_signals=torch.rand(40, 4), covars=covars, backgrounds=torch.ones(2, 3),
        absgrad=True, packed=packed,
    )  # fmt: skip
    assert out.shape == (2, 24, 24, 4)
    assert meta["render_extra_signals"].shape == (2, 24, 24, 4)
    passes = [name for name in fake.launched if name.startswith("cs_raster_fwd")]
    assert passes == ["cs_raster_fwd_c8_t16"] * 2  # colour, depth and four signals: one pass per camera
    assert ("cs_projection_fwd" in fake.launched) == (given == "scales")
    out.sum().backward()
    assert means.grad is not None
    assert meta["means2d"].absgrad.shape == ((80, 2) if packed else (2, 40, 2))  # the fake projection sees them all


def test_the_kernel_tier_has_no_gradient_for_the_intrinsics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda, "launch", FakeKernels())
    (means, quats, scales, opacities, sh), (viewmats, Ks) = _scene(), _cameras()
    call = (means, quats, scales, opacities, sh, viewmats, Ks.requires_grad_(), 24, 24)
    out, _, _ = rasterization(*call, sh_degree=1, backend="cuda")
    with pytest.raises(NotImplementedError, match="intrinsics K"):
        out.sum().backward()


@pytest.mark.gpu
def test_the_kernel_tier_with_many_channels_and_covariances() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    (means, quats, scales, opacities, sh), (viewmats, Ks) = _scene(), _cameras()
    features = torch.rand(40, 7, generator=torch.Generator().manual_seed(2))
    means, quats, scales, opacities, sh, viewmats, Ks, features = (
        t.cuda() for t in (means, quats, scales, opacities, sh, viewmats, Ks, features)
    )
    call = (viewmats, Ks, 24, 24)
    want, alphas, _ = rasterization(
        means, quats, scales, opacities, features, *call, render_mode="RGB+D", backend="reference"
    )
    for covars in (None, ref.covariance_3d(scales, quats)):
        out, alpha, meta = rasterization(
            means, quats, scales, opacities, features[:, :4], *call, render_mode="RGB+D", extra_signals=features[:, 4:],
            covars=covars,
        )  # fmt: skip
        got = torch.cat([out[..., :4], meta["render_extra_signals"], out[..., 4:]], dim=-1)
        assert torch.allclose(alpha, alphas, atol=5e-3)
        assert torch.allclose(got[..., :7], want[..., :7], atol=5e-3)
        assert torch.allclose(got[..., 7], want[..., 7], atol=2e-2)


def test_what_is_not_covered_says_so() -> None:
    scene, (viewmats, Ks) = _scene(), _cameras()
    call = (*scene, viewmats, Ks, 24, 24)
    with pytest.raises(NotImplementedError, match="camera_model='fisheye'"):
        rasterization(*call, sh_degree=1, camera_model="fisheye")
    with pytest.raises(NotImplementedError, match="with_eval3d=True"):
        rasterization(*call, sh_degree=1, with_ut=False, with_eval3d=True)
    with pytest.raises(NotImplementedError, match="SH of 2 channels with the kernels"):
        rasterization(*call[:4], scene[4][..., :2], *call[5:], sh_degree=1, backend="cuda")
    with pytest.raises(NotImplementedError, match="tile_size=8 with the kernels"):
        rasterization(*call, sh_degree=1, tile_size=8, backend="cuda")
    with pytest.raises(TypeError, match="unexpected keyword argument 'colour'"):
        rasterization(*call, sh_degree=1, colour=1)
    with pytest.raises(NotImplementedError, match="sparse_grad=True"):
        rasterization(*call, sh_degree=1, sparse_grad=True)
    unknown: list[dict[str, Any]] = [{"rasterize_mode": "antialias"}, {"render_mode": "RGB-Ed"}]
    for option in unknown:
        with pytest.raises(NotImplementedError, match=r"(antialias|RGB-Ed)' is"):
            rasterization(*call, sh_degree=1, **option)
    Shutter = Enum("Shutter", ["GLOBAL", "ROLLING_TOP_TO_BOTTOM"])  # as in gsplat, whose default is GLOBAL
    with pytest.raises(NotImplementedError, match="rolling_shutter="):
        rasterization(*call, sh_degree=1, rolling_shutter=Shutter.ROLLING_TOP_TO_BOTTOM)
    defaults: dict[str, Any] = {"camera_model": "pinhole", "return_normals": False, "rolling_shutter": Shutter.GLOBAL}
    rasterization(*call, sh_degree=1, tile_size=None, channel_chunk=8, **defaults)

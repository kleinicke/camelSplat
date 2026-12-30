"""The kernel tier: launch code against the C prototypes (no GPU), and results against the reference tier (GPU)."""

from __future__ import annotations

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from camelsplat import (
    _kernels,
)
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.data.view import View
from camelsplat.ops import cuda
from camelsplat.ops import reference as ref
from camelsplat.render import BACKENDS, Splats, render
from camelsplat.scene.gaussians import (
    from_points,
)
from fakes import FakeKernels


def _scene(n: int, seed: int = 0, device: str = "cpu", sh_rows: int = 15) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    scene = {
        "means": torch.cat([torch.rand(n, 2, generator=g) - 0.5, 2 + torch.rand(n, 1, generator=g)], 1),
        "quats": torch.rand(n, 4, generator=g) - 0.5,
        "scales": 0.03 + 0.1 * torch.rand(n, 3, generator=g),
        "opacities": 0.2 + 0.7 * torch.rand(n, generator=g),
        "sh0": torch.rand(n, 1, 3, generator=g) - 0.5,
        "shN": 0.2 * (torch.rand(n, sh_rows, 3, generator=g) - 0.5),
    }
    return {k: v.to(device) for k, v in scene.items()}


def _camera(width: int, height: int, focal: float, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    K = torch.tensor([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    viewmat = torch.eye(4)
    viewmat[:3, 3] = torch.tensor([0.05, -0.03, 0.1])
    return viewmat.to(device), K.to(device)


# ----------------------------------------------------------------------------------------------- no GPU


def test_prototypes_cover_the_library() -> None:
    protos = cuda.prototypes()
    assert list(cuda.libraries().values()).count("splat") == 49
    for name in protos:
        assert set(cuda.signature(name)) <= set("pilf"), name
    assert cuda.signature("cs_projection_fwd") == "ipppppiiffffpppp"
    assert cuda.signature("cs_intersect_emit_tiles_i16") == "ippppppiiipp"
    assert cuda.signature("cs_raster_bwd_c3_abs1") == "lppppppiiiippppppp"
    assert cuda.signature("cs_raster_bwd_c3_abs1_det") == cuda.signature("cs_raster_bwd_c8_abs1") + "f"
    assert protos["cs_raster_bwd_c3_abs0_det"][17] == ("long long*", "out")
    assert protos["cs_raster_fwd_c3_t16"][7] == ("unsigned char*", "masks")
    assert cuda.signature("cs_ssim_l1_fwd") == "iiiffpppppipi"  # a comment sits between its parameters and its body


def test_parse_prototypes_rejects_unpassable_types() -> None:
    source = 'extern "C" __global__ void __launch_bounds__(64) k(const double x, float *__restrict__ y // [N]\n)\n{\n}'
    assert cuda.parse_prototypes(source) == {"k": (("double", "x"), ("float*", "y"))}


def test_bits_for_count() -> None:
    assert [cuda.bits_for_count(c) for c in (0, 1, 2, 3, 4, 5, 1024, 1025)] == [0, 0, 1, 2, 2, 3, 10, 11]


@pytest.mark.parametrize("sh_degree", [0, 1, 3])
def test_launches_match_the_prototypes(monkeypatch: pytest.MonkeyPatch, sh_degree: int) -> None:
    fake = FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    s = {k: v.requires_grad_() for k, v in _scene(7).items()}
    viewmat, K = _camera(40, 33, 45.0)
    background = torch.tensor([0.1, 0.2, 0.3], requires_grad=True)
    out = cuda.render(
        s["means"], s["quats"], s["scales"], s["opacities"], s["sh0"], s["shN"], viewmat.requires_grad_(), K, 40, 33,
        sh_degree=sh_degree, background=background, absgrad=True,
    )  # fmt: skip
    assert out.image.shape == (33, 40, 3)
    assert out.alpha.shape == (33, 40)
    assert out.radii.shape == (7,)
    assert out.radii.dtype == torch.int64
    assert out.depth is None
    (out.image.sum() + out.alpha.sum()).backward()
    assert out.means2d.grad is not None
    assert background.grad is not None
    for name, param in s.items():
        if name == "shN" and sh_degree == 0:
            continue
        assert param.grad is not None, name
        assert param.grad.shape == param.shape, name
    forward = ["cs_projection_fwd", "cs_sh_l1plus_fwd", "cs_intersect_count", "cs_intersect_emit_tiles_i16"]
    forward += ["cs_raster_fwd_c3_t16"]
    backward = ["cs_raster_bwd_c3_abs1", f"cs_sh_l1plus_bwd_d{sh_degree}", "cs_projection_bwd"]
    if sh_degree == 0:
        forward.remove("cs_sh_l1plus_fwd")
        backward.remove("cs_sh_l1plus_bwd_d0")
    assert fake.launched[: len(forward)] == forward
    assert sorted(fake.launched[len(forward) :]) == sorted(backward)


def _sh_kernels(name: str, _device: object, _grid: object, _threads: object, args: tuple) -> None:
    """The two SH kernels with their own addressing: from the pointers they get, `K` rows from Gaussian to Gaussian."""
    backward = name.startswith("cs_sh_l1plus_bwd_d")
    n, k, channels = args[:3]
    degree, args = (int(name[-1]), args[3:]) if backward else (args[3], args[4:])
    used = (degree + 1) ** 2 - 1
    means, viewmat, coefficients, mask = args[:4]
    rows = torch.as_strided(coefficients, (n, used, channels), (k * channels, channels, 1)).clone()
    with torch.enable_grad():
        rows, dirs = rows.requires_grad_(), (means + viewmat[:3, :3].T @ viewmat[:3, 3]).detach().requires_grad_()
        basis = ref.sh_basis(degree, torch.nn.functional.normalize(dirs, dim=-1))[:, 1:]
        colors = (basis[..., None] * rows).sum(dim=1) * mask[:, None]
    if not backward:
        args[4].copy_(colors.detach())
        return
    v_rows, v_means = torch.autograd.grad(colors, (rows, dirs), args[4])
    written = torch.as_strided(args[5], (n, k, channels), (k * channels, channels, 1))  # inside its buffer, or an error
    written.zero_()[:, :used] = v_rows
    args[6].add_(v_means)


def _colours(sh_degree: int, device: str, *, pair: bool) -> list[tuple[torch.Tensor, ...]]:
    """Colours of the visible Gaussians and the gradients for means, camera and coefficients: kernels, reference."""
    s = _scene(50, device=device)
    viewmat, _ = _camera(64, 64, 60.0, device)
    mask = torch.arange(50, device=device) % 3 > 0
    weights = torch.rand(50, 3, generator=torch.Generator().manual_seed(1)).to(device) * mask[:, None]
    coefficients = (s["sh0"], s["shN"]) if pair else (torch.cat([s["sh0"], s["shN"]], dim=1), None)
    results = []
    for kernels in (True, False):
        leaves = [t.clone().requires_grad_() for t in (s["means"], viewmat, *coefficients) if t is not None]
        means, view, *sh = leaves
        if kernels:
            colors = cuda.view_colors(sh_degree, means, view, sh[0], sh[1] if pair else None, mask)
        else:
            colors = ref.sh_to_color(sh_degree, means + view[:3, :3].T @ view[:3, 3], torch.cat(sh, dim=1))
        (colors * weights).sum().backward()
        assert all(t.grad is not None for t in sh)  # zeros above the degree: without a gradient Adam skips a tensor
        results.append((colors[mask], *(torch.zeros_like(t) if t.grad is None else t.grad for t in leaves)))
    return results


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("sh_degree", [0, 1, 2, 3])
def test_colours_and_their_gradients(monkeypatch: pytest.MonkeyPatch, sh_degree: int, pair: bool) -> None:  # noqa: FBT001
    monkeypatch.setattr(cuda, "launch", _sh_kernels)
    results = _colours(sh_degree, "cpu", pair=pair)
    for got, want in zip(*results, strict=True):
        assert torch.allclose(got, want, atol=1e-5)
    assert (float(results[0][2].abs().max()) > 0) == (sh_degree > 0)  # the camera's


def test_empty_scene_and_empty_view(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    viewmat, K = _camera(16, 16, 20.0)
    s = _scene(0)
    out = cuda.render(s["means"], s["quats"], s["scales"], s["opacities"], s["sh0"], s["shN"], viewmat, K, 16, 16)
    assert fake.launched == ["cs_raster_fwd_c3_t16"]  # writes the background; nothing else has work
    assert out.radii.shape == (0,)


def test_sizes_may_be_integers_of_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda, "launch", FakeKernels())
    centres, radii, depths = torch.full((5, 2), 8.0), torch.full((5, 2), 4, dtype=torch.int32), torch.ones(5)
    width: Any = np.int64(33)
    height: Any = torch.tensor(24)
    tiles = cuda.intersect(centres, radii, depths, None, None, width, height)
    assert (tiles.width, tiles.height) == (3, 2)


def test_inputs_are_checked() -> None:
    s = _scene(3)
    viewmat, K = _camera(16, 16, 20.0)
    with pytest.raises(TypeError, match="means must be float32"):
        cuda.project(s["means"].double(), s["quats"], s["scales"], viewmat, K, 16, 16)
    with pytest.raises(ValueError, match="quats must have shape"):
        cuda.project(s["means"], s["quats"][:, :3], s["scales"], viewmat, K, 16, 16)
    with pytest.raises(ValueError, match="SH degree"):
        cuda.spherical_harmonics(-1, s["means"], viewmat, s["sh0"], s["shN"])
    with pytest.raises(NotImplementedError, match="no gradient for K"):  # it would stay None without a word
        cuda.render(*s.values(), viewmat, K.requires_grad_(), 16, 16)
    with pytest.raises(TypeError, match="radii must be int32"):
        cuda.intersect(s["means"][:, :2], torch.zeros(3, 2), s["means"][:, 2], s["scales"], s["opacities"], 16, 16)


def test_backend_needs_cuda() -> None:
    points = torch.rand(4, 3)
    viewmat, K = _camera(16, 16, 20.0)
    with pytest.raises(_kernels.KernelUnavailableError):
        render(from_points(points, torch.rand(4, 3)), View(viewmat, K, 16, 16), backend="cuda")


# -------------------------------------------------------------------------------------------------- GPU

gpu = pytest.mark.gpu


def _need_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


def _reference_from_kernel_footprint(
    s: dict[str, torch.Tensor], viewmat: torch.Tensor, K: torch.Tensor, width: int, height: int, sh_degree: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The reference tier, binned with the kernels' radii: both then cut each Gaussian at alpha < 1/255."""
    with torch.no_grad():
        radii = cuda.project(s["means"], s["quats"], s["scales"], viewmat, K, width, height)[0].amax(dim=-1).long()
    proj = ref.project_pinhole(s["means"], ref.covariance_3d(s["scales"], s["quats"]), viewmat, K, width, height)
    cam_pos = -viewmat[:3, :3].T @ viewmat[:3, 3]
    coeffs = torch.cat([s["sh0"], s["shN"]], dim=1)
    colors = ref.sh_to_color(sh_degree, s["means"] - cam_pos, coeffs)
    if proj.means2d.requires_grad:
        proj.means2d.retain_grad()
    ras = ref.rasterize(proj.means2d, proj.conics, colors, s["opacities"], proj.depths, radii, width, height)
    return ras.image, ras.alpha, proj.means2d


@gpu
def test_projection_matches_reference() -> None:
    _need_gpu()
    s = _scene(500, device="cuda")
    viewmat, K = _camera(96, 80, 90.0, "cuda")
    radii, means2d, depths, conics = cuda.project(s["means"], s["quats"], s["scales"], viewmat, K, 96, 80)
    proj = ref.project_pinhole(s["means"], ref.covariance_3d(s["scales"], s["quats"]), viewmat, K, 96, 80)
    seen = (radii > 0).all(dim=-1)
    assert int(seen.sum()) > 400
    assert torch.equal(seen, proj.radii > 0)
    assert torch.allclose(means2d[seen], proj.means2d[seen], atol=1e-3)
    assert torch.allclose(depths[seen], proj.depths[seen], atol=1e-5)
    assert torch.allclose(conics[seen], proj.conics[seen], rtol=1e-3, atol=1e-5)


@gpu
@pytest.mark.parametrize("sh_degree", [0, 1, 2, 3])
def test_colours_match_reference(sh_degree: int) -> None:
    _need_gpu()
    s = _scene(300, device="cuda")
    viewmat, _ = _camera(64, 64, 60.0, "cuda")
    colors = cuda.spherical_harmonics(sh_degree, s["means"], viewmat, s["sh0"], s["shN"])
    cam_pos = -viewmat[:3, :3].T @ viewmat[:3, 3]
    expected = ref.sh_to_color(sh_degree, s["means"] - cam_pos, torch.cat([s["sh0"], s["shN"]], dim=1))
    assert torch.allclose((colors + 0.5).clamp_min(0.0), expected, atol=1e-5)


@gpu
@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("sh_degree", [0, 1, 2, 3])
def test_colour_gradients_match_reference(sh_degree: int, pair: bool) -> None:  # noqa: FBT001
    _need_gpu()
    for got, want in zip(*_colours(sh_degree, "cuda", pair=pair), strict=True):
        assert torch.allclose(got, want, rtol=1e-3, atol=1e-4)


@gpu
@pytest.mark.parametrize(("width", "height"), [(96, 80), (50, 37)])
def test_image_matches_reference(width: int, height: int) -> None:
    _need_gpu()
    s = _scene(400, device="cuda")
    viewmat, K = _camera(width, height, 90.0, "cuda")
    background = torch.tensor([0.1, 0.2, 0.3], device="cuda")
    out = cuda.render(
        s["means"], s["quats"], s["scales"], s["opacities"], s["sh0"], s["shN"], viewmat, K, width, height,
        background=background,
    )  # fmt: skip
    image, alpha, _ = _reference_from_kernel_footprint(s, viewmat, K, width, height, 3)
    image = image + (1 - alpha[..., None]) * background
    assert float(alpha.mean()) > 0.2  # the scene covers a good part of the view
    assert torch.allclose(out.alpha, alpha, atol=2e-4)
    assert torch.allclose(out.image, image, atol=2e-4)
    assert out.depths.shape == (400,)


@gpu
def test_gradients_match_reference() -> None:
    _need_gpu()
    width, height = 64, 48
    viewmat, K = _camera(width, height, 70.0, "cuda")
    weight = torch.rand(height, width, 3, generator=torch.Generator().manual_seed(5)).cuda()
    grads: list[dict[str, torch.Tensor]] = []
    for tier in ("cuda", "reference"):
        s = {k: v.requires_grad_() for k, v in _scene(200, device="cuda").items()}
        if tier == "cuda":
            out = cuda.render(
                s["means"], s["quats"], s["scales"], s["opacities"], s["sh0"], s["shN"], viewmat, K, width, height
            )
            image, alpha, means2d = out.image, out.alpha, out.means2d
        else:
            image, alpha, means2d = _reference_from_kernel_footprint(s, viewmat, K, width, height, 3)
        ((image * weight).sum() + 0.5 * alpha.sum()).backward()
        found = {**{k: v.grad for k, v in s.items()}, "means2d": means2d.grad}
        assert all(g is not None for g in found.values())
        grads.append({k: g for k, g in found.items() if g is not None})
    for name, expected in grads[1].items():
        got = grads[0][name]
        scale = float(expected.abs().max())
        assert scale > 0, name
        assert float((got - expected).abs().max()) < 2e-3 * scale, name


@gpu
@pytest.mark.parametrize("output", ["image", "alpha", "depth", "extras", "means2d", "depths"])
def test_no_gradient_is_missing(output: str) -> None:
    """Whatever the reference tier learns from an output of a render, the kernels learn too."""
    _need_gpu()
    reached: list[set[str]] = []
    for tier in ("cuda", "reference"):
        inputs = _scene(200, device="cuda") | {"viewmat": _camera(64, 48, 70.0, "cuda")[0]}
        inputs |= {"background": torch.full((3,), 0.2, device="cuda"), "extra": torch.rand(200, 2, device="cuda")}
        for value in inputs.values():
            value.requires_grad_()
        view = View(inputs["viewmat"], _camera(64, 48, 70.0, "cuda")[1], 64, 48)
        splats = Splats(**{name: inputs[name] for name in Splats._fields})
        out = BACKENDS[tier](
            splats, view, sh_degree=3, background=inputs["background"], extras={"extra": inputs["extra"]}, depth=True,
            absgrad=False, antialiased=False,
        )  # fmt: skip
        value = out.extras["extra"] if output == "extras" else getattr(out, output)
        value[out.radii > 0 if output in {"means2d", "depths"} else ...].square().sum().backward()
        reached.append({name for name, x in inputs.items() if x.grad is not None and bool(x.grad.any())})
    assert reached[0] == reached[1]
    assert "means" in reached[0]


@gpu
def test_absgrad_and_background_gradient() -> None:
    _need_gpu()
    s = _scene(200, device="cuda")
    viewmat, K = _camera(64, 48, 70.0, "cuda")
    background = torch.tensor([0.1, 0.2, 0.3], device="cuda", requires_grad=True)
    means = s["means"].requires_grad_()
    out = cuda.render(
        means, s["quats"], s["scales"], s["opacities"], s["sh0"], s["shN"], viewmat, K, 64, 48,
        background=background, absgrad=True,
    )  # fmt: skip
    out.image.sum().backward()
    grad, background_grad, absgrad = out.means2d.grad, background.grad, out.means2d_abs
    assert grad is not None
    assert absgrad is not None
    assert background_grad is not None
    assert bool((absgrad >= grad.abs() - 1e-4).all())  # sum of |g| over pixels bounds |sum of g|
    assert float(absgrad.sum()) > float(grad.abs().sum())
    assert torch.allclose(background_grad, (1 - out.alpha).sum().expand(3), rtol=1e-4)


@gpu
def test_tile_lists_are_sorted_by_depth() -> None:
    """Each tile lists its Gaussians from near to far, ties by index, and each Gaussian is in as many as counted."""
    _need_gpu()
    width, height = 320, 240
    s = _scene(20000, device="cuda")
    viewmat, K = _camera(width, height, 70.0, "cuda")
    radii, means2d, depths, conics = cuda.project(s["means"], s["quats"], s["scales"], viewmat, K, width, height)
    depths[::7] = depths[0]  # ties: both keep index order
    opacities = s["opacities"].contiguous()
    tile_w, tile_h = -(-width // cuda.TILE_SIZE), -(-height // cuda.TILE_SIZE)
    n, n_tiles, bits = len(depths), tile_w * tile_h, cuda.bits_for_count(tile_w * tile_h)
    common = (n, means2d, radii, depths, conics, opacities)
    grid = (cuda.TILE_SIZE, tile_w, tile_h, bits, 0, 0, n_tiles)
    counts = torch.zeros(n, dtype=torch.int32, device="cuda")
    cuda.launch("cs_intersect_count", depths.device, cuda.blocks(n), 256, (*common, *grid, counts))
    n_isects = int(counts.sum())
    assert n_isects > 10 * n_tiles
    offsets = torch.empty(n_tiles, dtype=torch.int64, device="cuda")
    ids = cuda.tile_lists(common, counts, tile_w, tile_h, offsets).long()
    assert torch.equal(torch.bincount(ids, minlength=n), counts.long())
    sizes = torch.diff(offsets, append=torch.tensor([n_isects], device="cuda"))
    tiles = torch.repeat_interleave(torch.arange(n_tiles, device="cuda"), sizes)
    by_depth = torch.sort(depths, stable=True).indices
    place = torch.empty_like(by_depth)
    place[by_depth] = torch.arange(n, device="cuda")  # of each Gaussian in the order of depth, ties by index
    assert bool((torch.diff(tiles * n + place[ids]) > 0).all())  # sorted, and none twice in a tile
    corner = torch.stack([tiles % tile_w, tiles // tile_w], -1) * cuda.TILE_SIZE
    assert bool((corner <= means2d[ids] + radii[ids]).all())  # only tiles that the Gaussian's box touches
    assert bool((corner + cuda.TILE_SIZE >= means2d[ids] - radii[ids]).all())


@gpu
def test_forward_is_reproducible_and_culls() -> None:
    _need_gpu()
    s = _scene(300, device="cuda")
    s["means"][:10, 2] = -1.0  # behind the camera
    viewmat, K = _camera(64, 64, 60.0, "cuda")
    args = (s["means"], s["quats"], s["scales"], s["opacities"], s["sh0"], s["shN"], viewmat, K, 64, 64)
    a, b = cuda.render(*args), cuda.render(*args)
    assert torch.equal(a.image, b.image)
    assert torch.equal(a.radii[:10], torch.zeros(10, dtype=torch.int64, device="cuda"))
    assert bool(torch.isfinite(a.image).all())


@gpu
@pytest.mark.slow
def test_training_reduces_the_loss() -> None:
    _need_gpu()
    from camelsplat.data.synthetic import synthetic_scene  # noqa: PLC0415
    from camelsplat.train.run import Run  # noqa: PLC0415

    scene, _ = synthetic_scene()
    losses: list[float] = []
    run = Run(scene, strategy="classic", steps=150, device="cuda", backend="cuda", sh_degree_interval=50)
    run.train(progress=lambda run: losses.append(float(run.losses["loss"])))
    assert sum(losses[-10:]) < 0.7 * sum(losses[:10])


@gpu
def test_depth_and_extras_match_the_reference_tier() -> None:
    _need_gpu()
    scene, truth = synthetic_scene()
    truth = truth.to("cuda")
    viewmat, K = scene.viewmats[0].cuda(), scene.Ks[0].cuda()
    width, height = scene.sizes[0]
    means = truth.params["means"]
    extras = {"position": means.detach() * 0.5, "two": torch.rand(len(truth), 2, device="cuda")}
    fast = render(truth, View(viewmat, K, width, height), backend="cuda", extras=extras, depth=True)
    slow = render(truth, View(viewmat, K, width, height), backend="reference", extras=extras, depth=True)
    assert fast.depth is not None
    assert slow.depth is not None
    assert fast.depth.shape == (height, width)
    assert fast.extras["two"].shape == (height, width, 2)
    # The tiers cut a Gaussian's footprint differently, so they agree closely, not exactly.
    assert float((fast.depth - slow.depth).abs().mean()) < 0.02 * float(slow.depth.abs().mean())
    for name in extras:
        assert float((fast.extras[name] - slow.extras[name]).abs().mean()) < 0.02
    fast.depth.sum().backward()
    assert means.grad is not None
    assert float(means.grad.abs().sum()) > 0
    assert render(truth, View(viewmat, K, width, height), backend="cuda").depth is None

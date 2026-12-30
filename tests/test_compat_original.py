"""The original-style rasteriser against camelSplat's own render."""

import math
from typing import Any

import pytest
import torch

from camelsplat import View, render
from camelsplat.compat import original
from camelsplat.compat.original import GaussianRasterizer
from camelsplat.ops import cuda
from camelsplat.scene.gaussians import SCHEMA_3DGS, Gaussians
from fakes import FakeKernels
from original_scene import BACKGROUND, H, W, camera, gaussians, grads, primitives, settings, train


@pytest.mark.parametrize("cx", [W / 2, 13.0])
def test_equals_our_render(cx: float) -> None:
    g, (viewmat, K) = gaussians(), camera(cx)
    image, radii = GaussianRasterizer(raster_settings=settings(viewmat, K))(**primitives(g))
    own = render(g, View(viewmat, K, W, H), sh_degree=1, background=BACKGROUND)
    assert image.shape == (3, H, W)
    assert float(own.alpha.mean()) > 0.2
    assert torch.allclose(image.permute(1, 2, 0), own.image, atol=1e-6)
    assert torch.equal(radii, own.radii)


def test_gradients_and_the_densification_signal() -> None:
    g, (viewmat, K) = gaussians(), camera()
    params = train(g)
    weights = torch.rand(H, W, 3, generator=torch.Generator().manual_seed(1))
    own = render(g, View(viewmat, K, W, H), sh_degree=1, background=BACKGROUND)
    (own.image * weights).sum().backward()
    want = grads(params)
    call = primitives(g)
    call["means2D"] = torch.rand(g.params["means"].shape, requires_grad=True)  # the values must not matter
    rasterizer = GaussianRasterizer(raster_settings=settings(viewmat, K))
    image = rasterizer(**call)[0]
    (image.permute(1, 2, 0) * weights).sum().backward()
    assert torch.allclose(image.permute(1, 2, 0), own.image, atol=1e-6)
    for got, expected in zip(grads(params), want, strict=True):
        assert torch.allclose(got, expected, rtol=1e-3, atol=1e-4)
    signal, pixels = call["means2D"].grad, own.means2d.grad
    assert signal is not None
    assert pixels is not None
    assert float(pixels.abs().max()) > 0
    assert torch.allclose(signal[:, :2], pixels * torch.tensor([W / 2, H / 2]), rtol=1e-3, atol=1e-3)
    assert bool((signal[:, 2] == 0).all())


def test_coefficients_as_a_pair() -> None:
    g, rasterizer = gaussians(), GaussianRasterizer(settings(*camera()))
    call = primitives(g)
    want, _ = rasterizer(**call)
    call["shs"] = (g.params["sh0"], g.params["shN"])
    assert torch.equal(rasterizer(**call)[0], want)


def test_plain_colours_and_the_scale_factor() -> None:
    g, (viewmat, K) = gaussians(), camera()
    call = primitives(g)
    del call["shs"]
    values = torch.rand(40, 3, generator=torch.Generator().manual_seed(2)) - 0.5  # negative ones stay negative
    halving = settings(viewmat, K, scale_modifier=0.5, bg=torch.zeros(3))
    image, _ = GaussianRasterizer(halving)(**call, colors_precomp=values)
    halved = Gaussians({**g.params, "scales": g.params["scales"].detach() - math.log(2)}, SCHEMA_3DGS)
    own = render(halved, View(viewmat, K, W, H), extras={"values": values})
    assert float(own.extras["values"].min()) < -0.1
    assert torch.allclose(image.permute(1, 2, 0), own.extras["values"], atol=1e-6)


def test_everything_else_by_name() -> None:
    g, (viewmat, K) = gaussians(), camera()
    train(g)
    features = torch.rand(40, 16, generator=torch.Generator().manual_seed(3))
    rasterizer = GaussianRasterizer(settings(viewmat, K))
    call = primitives(g)
    out = rasterizer.render(**call, depth=True, extras={"f": features}, absgrad=True, antialiased=True)
    own = render(
        g, View(viewmat, K, W, H), sh_degree=1, background=BACKGROUND, depth=True, extras={"f": features}, absgrad=True,
        antialiased=True,
    )  # fmt: skip
    for result in (out, own):
        result.image.sum().backward()
    assert out.depth is not None
    assert own.depth is not None
    assert torch.allclose(out.depth, own.depth, atol=1e-5)
    assert torch.allclose(out.alpha, own.alpha, atol=1e-6)
    assert torch.allclose(out.extras["f"], own.extras["f"], atol=1e-5)
    assert out.means2d_abs is not None
    assert own.means2d_abs is not None
    assert torch.allclose(out.means2d_abs, own.means2d_abs, rtol=1e-3, atol=1e-4)


def test_the_camera_gets_its_gradient() -> None:
    g, (viewmat, K) = gaussians(), camera()
    poses = []
    for adapter in (False, True):
        pose = viewmat.clone().requires_grad_()
        if adapter:
            image = GaussianRasterizer(settings(pose, K))(**primitives(g))[0].permute(1, 2, 0)
        else:
            image = render(g, View(pose, K, W, H), sh_degree=1, background=BACKGROUND).image
        (image**2).sum().backward()
        assert pose.grad is not None
        poses.append(pose.grad)
    assert float(poses[0].abs().max()) > 1
    assert torch.allclose(*poses, rtol=1e-3, atol=1e-3)


def test_what_is_not_covered_raises() -> None:
    g, (viewmat, K) = gaussians(), camera()
    call = primitives(g)

    def draw(changed: dict[str, Any] | None = None, **changes: Any) -> None:
        GaussianRasterizer(settings(viewmat, K, **changed or {}))(**call | changes)

    draw()
    for name in ("prefiltered", "debug"):
        with pytest.raises(NotImplementedError, match=name):
            draw({name: True})
    with pytest.raises(NotImplementedError, match="cov3D_precomp"):
        draw(cov3D_precomp=torch.rand(40, 6))
    with pytest.raises(NotImplementedError, match="campos"):
        draw({"campos": torch.zeros(3)})
    with pytest.raises(ValueError, match="one pinhole camera"):
        draw({"tanfovx": 0.5})
    with pytest.raises(ValueError, match="either shs or colors_precomp"):
        draw(colors_precomp=torch.rand(40, 3))
    with pytest.raises(ValueError, match="sh_degree 2 needs 9"):
        draw({"sh_degree": 2})
    with pytest.raises(ValueError, match=r"scales \[N, 3\]"):
        draw(scales=torch.rand(40, 2))
    with pytest.raises(TypeError, match="unexpected keyword"):
        draw(confidence=torch.rand(40, 1))
    with pytest.raises(TypeError, match="unexpected keyword"):
        draw({"antialiasing": True})


@pytest.mark.parametrize("plain", [False, True])
def test_the_kernel_tier_is_wired(monkeypatch: pytest.MonkeyPatch, plain: bool) -> None:  # noqa: FBT001
    fake = FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    monkeypatch.setattr(original, "uses_kernels", lambda _: True)
    g, (viewmat, K) = gaussians(), camera()
    train(g)
    call = primitives(g)
    if plain:
        call["colors_precomp"] = call.pop("shs")[:, 0]
    image = GaussianRasterizer(settings(viewmat, K))(**call)[0]
    assert image.shape == (3, H, W)
    image.sum().backward()
    assert call["means2D"].grad is not None
    assert "cs_raster_bwd_c3_abs0" in fake.launched
    assert any(name.startswith("cs_sh_") for name in fake.launched) != plain


@pytest.mark.gpu
def test_the_kernel_tier_matches_our_render() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    g, (viewmat, K) = gaussians(device="cuda"), camera(device="cuda")
    params = train(g)
    rasterizer = GaussianRasterizer(settings(viewmat, K))
    call = primitives(g)
    image = rasterizer(**call)[0].permute(1, 2, 0)
    (image**2).sum().backward()
    got = grads(params)
    own = render(g, View(viewmat, K, W, H), sh_degree=1, background=BACKGROUND.cuda(), backend="cuda")
    (own.image**2).sum().backward()
    assert torch.allclose(image, own.image, atol=1e-5)
    for a, b in zip(got, grads(params), strict=True):
        assert torch.allclose(a, b, rtol=1e-2, atol=1e-3)
    signal, pixels = call["means2D"].grad, own.means2d.grad
    assert signal is not None
    assert pixels is not None
    assert torch.allclose(signal[:, :2], pixels * pixels.new_tensor([W / 2, H / 2]), rtol=1e-2, atol=1e-2)

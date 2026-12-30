"""One raster pass for colour, depth and further values: images and every gradient against the reference tier.

Each comparison runs twice: on a GPU (`-m gpu`), and on the CPU with the kernels' own sources compiled by g++
(`host_kernels.py`). The reference is float64.
"""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING, Any

import pytest
import torch

from camelsplat.compat import gsplat as compat
from camelsplat.compat import original
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.ops import cuda
from camelsplat.ops import reference as ref
from camelsplat.scene.gaussians import from_points
from camelsplat.train.fused import FusedStep
from camelsplat.train.loss import image_loss
from camelsplat.train.run import Run
from camelsplat.train.strategy import DefaultStrategy
from fakes import FakeKernels
from host_kernels import HostKernels

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.data.view import View

WIDTH, HEIGHT = 50, 37  # no multiple of the tile size
TOLERANCE = 2e-3  # of the largest value, as in test_cuda.py
ALL_TERMS = ("image", "alpha", "depth", "normal", "value", "params")


@pytest.fixture(
    params=[
        pytest.param("cpu", marks=pytest.mark.slow),
        pytest.param("cpu-backwards", marks=pytest.mark.slow),
        pytest.param("cuda", marks=pytest.mark.gpu),
    ]
)
def device(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        return "cuda"
    monkeypatch.setattr(cuda, "launch", HostKernels(backwards=request.param == "cpu-backwards"))
    return "cpu"


def error(got: Tensor | None, want: Tensor | None) -> float:
    """Largest difference, relative to the largest value of `want`."""
    assert got is not None
    assert want is not None
    assert got.shape == want.shape
    assert bool(torch.isfinite(got).all())
    scale = float(want.detach().abs().max())
    assert scale > 0
    return float((got.detach().double().cpu() - want.detach().double().cpu()).abs().max()) / scale


# ---------------------------------------------------------------------------------- the rasterizer on its own


def flat_scene(channels: int, device: str, n: int = 150) -> dict[str, Tensor]:
    """Projected Gaussians with `channels` values each; the fourth is the depth, as `render` packs it."""
    g = torch.Generator().manual_seed(channels)
    size = torch.tensor([WIDTH, HEIGHT], dtype=torch.float32)
    axes = (torch.rand(n, 2, 2, generator=g) - 0.5) * 9
    cov = axes @ axes.transpose(1, 2) + 0.3 * torch.eye(2)
    inverse = torch.linalg.inv(cov)
    depths = 2 + 6 * torch.rand(n, generator=g)
    values = 2 * torch.rand(n, channels, generator=g) - 0.5
    if channels > 3:
        values[:, 3] = depths
    radii = torch.ceil(math.sqrt(2 * math.log(255)) * cov.diagonal(dim1=1, dim2=2).sqrt()).to(torch.int32)
    out = {
        "means2d": (1.2 * torch.rand(n, 2, generator=g) - 0.1) * size,
        "conics": torch.stack([inverse[:, 0, 0], inverse[:, 0, 1], inverse[:, 1, 1]], dim=-1),
        "values": values,
        "opacities": 0.05 + 0.94 * torch.rand(n, generator=g),
        "background": torch.rand(channels, generator=g),
        "depths": depths,
        "radii": radii,
    }
    return {k: v.to(device) for k, v in out.items()}


INPUTS = ("means2d", "conics", "values", "opacities", "background")


def blend(scene: dict[str, Tensor], *, absgrad: bool = False) -> tuple[dict[str, Tensor], Tensor, Tensor, Any]:
    """The kernels: leaves, image, alpha and the absolute-gradient buffer."""
    s = {k: scene[k].clone().requires_grad_() for k in INPUTS}
    buffer = torch.zeros_like(s["means2d"], requires_grad=False) if absgrad else None
    flat = [scene[k] for k in ("means2d", "radii", "depths", "conics", "opacities")]
    tiles = cuda.intersect(*flat, WIDTH, HEIGHT)
    args = (s["means2d"], s["conics"], s["values"], s["opacities"], tiles, WIDTH, HEIGHT)
    image, alpha = cuda.rasterize(*args, background=s["background"], absgrad=buffer)
    return s, image, alpha[..., 0], buffer


def blend_reference(
    scene: dict[str, Tensor], *, absgrad: bool = False
) -> tuple[dict[str, Tensor], Tensor, Tensor, Any]:
    s = {k: scene[k].double().cpu().requires_grad_() for k in INPUTS}
    buffer = torch.zeros_like(s["means2d"], requires_grad=False) if absgrad else None
    radii = scene["radii"].amax(dim=-1).long().cpu()
    args = (s["means2d"], s["conics"], s["values"], s["opacities"], scene["depths"].double().cpu(), radii)
    out = ref.rasterize(*args, WIDTH, HEIGHT, absgrad=buffer)
    return s, out.image + (1 - out.alpha[..., None]) * s["background"], out.alpha, buffer


def pixel_weights() -> Tensor:
    return torch.rand(HEIGHT, WIDTH, generator=torch.Generator().manual_seed(1)) - 0.3


@pytest.mark.parametrize("channels", [3, 4, 5, 8])
def test_blended_values_match_the_reference(device: str, channels: int) -> None:
    scene = flat_scene(channels, device)
    _, image, alpha, _ = blend(scene)
    _, expected, expected_alpha, _ = blend_reference(scene)
    assert image.shape == (HEIGHT, WIDTH, channels)
    assert float(alpha.mean()) > 0.5
    assert error(alpha, expected_alpha) < 2e-4
    for c in range(channels):
        assert error(image[..., c], expected[..., c]) < 2e-4, c


def gradient_errors(channels: int, device: str, *, absgrad: bool) -> dict[tuple[str, str], float]:
    """Error of the gradient of each input, for a loss on one output channel at a time and on the opacity.

    A loss on one channel must leave the values of the other channels without gradient, exactly.
    """
    scene = flat_scene(channels, device)
    weights = pixel_weights()
    out: dict[tuple[str, str], float] = {}
    for output in [*range(channels), "alpha"]:
        found = []
        for run in (blend, blend_reference):
            s, image, alpha, buffer = run(scene, absgrad=absgrad)
            target = image[..., output] if isinstance(output, int) else alpha
            (target * weights.to(target)).sum().backward()
            found.append({**{k: v.grad for k, v in s.items()}, **({"absgrad": buffer} if absgrad else {})})
        for name, want in found[1].items():
            got = found[0][name]
            if isinstance(output, int) and name in ("values", "background"):
                others = [c for c in range(channels) if c != output]
                assert got is not None
                assert want is not None
                assert not bool(got[..., others].any()), (output, name)
                out[str(output), name] = error(got[..., output], want[..., output])
            elif name in ("values", "background"):
                assert got is None or not bool(got.any()), name
            else:
                out[str(output), name] = error(got, want)
    return out


@pytest.mark.parametrize("absgrad", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("channels", [3, 4, 5, 8])
def test_every_gradient_matches_the_reference(
    device: str, channels: int, *, deterministic: bool, absgrad: bool
) -> None:
    with cuda.deterministic(deterministic):
        errors = gradient_errors(channels, device, absgrad=absgrad)
    assert_all_gradients(errors, channels, absgrad=absgrad)


def covered(scene: dict[str, Tensor]) -> dict[str, Tensor]:
    """The same scene behind four Gaussians that make every pixel opaque: most of the tile lists is not needed."""
    out = {k: v.clone() for k, v in scene.items()}
    out["means2d"][:4] = torch.tensor([WIDTH / 2, HEIGHT / 2], device=out["means2d"].device)
    out["conics"][:4] = out["conics"].new_tensor([1e-5, 0.0, 1e-5])
    out["radii"][:4] = 2000
    out["opacities"][:4] = 0.985
    out["depths"][:4] = torch.arange(1, 5) / 10
    return out


@pytest.mark.parametrize("absgrad", [False, True])
def test_what_lies_behind_opaque_pixels_is_left_out(device: str, *, absgrad: bool) -> None:
    scene, found = covered(flat_scene(3, device, n=2000)), []
    for run in (blend, blend_reference):
        s, image, alpha, buffer = run(scene, absgrad=absgrad)
        ((image * pixel_weights().to(image)[..., None]).square().sum() + alpha.square().sum()).backward()
        found.append({**{k: v.grad for k, v in s.items()}, **({"absgrad": buffer} if absgrad else {})})
    assert float(alpha.detach().min()) > 1 - 1e-3
    assert not bool(found[0]["values"][4:].any())
    errors = {k: error(found[0][k][:4], want[:4]) for k, want in found[1].items() if k != "background"}
    assert {k: e for k, e in errors.items() if not e < TOLERANCE} == {}


def assert_all_gradients(errors: dict[tuple[str, str], float], channels: int, *, absgrad: bool) -> None:
    assert len(errors) == channels * (6 if absgrad else 5) + (4 if absgrad else 3)
    assert {k: e for k, e in errors.items() if not e < TOLERANCE} == {}


def test_more_channels_do_not_change_the_colour(device: str) -> None:
    """The first channels of a wide pass are the colour kernel's image, and so are the gradients of a loss on them."""
    scene = flat_scene(8, device)
    seen = []
    for channels in (3, 4, 8):
        part = {**scene, "values": scene["values"][:, :channels], "background": scene["background"][:channels]}
        s, image, alpha, _ = blend(part)
        ((image[..., :3] * pixel_weights().to(device)[..., None]).sum() + alpha.square().sum()).backward()
        grads = [
            t.grad if t.grad is None or k not in ("values", "background") else t.grad[..., :3] for k, t in s.items()
        ]
        seen.append((image[..., :3], alpha, *grads))
    limit = 1e-6 if device == "cpu" else 1e-5
    for wide in seen[1:]:
        assert max(error(got, want) for got, want in zip(wide, seen[0], strict=True)) < limit


# --------------------------------------------------------------------------------------- render, end to end


def scene_3d(device: str, distance: float, n: int = 200) -> dict[str, Tensor]:
    """Gaussians that fill the view at `distance`, with a spread in depth of about a third of it."""
    g = torch.Generator().manual_seed(3)
    unit = torch.cat([torch.rand(n, 2, generator=g) - 0.5, 1 + 0.3 * torch.rand(n, 1, generator=g)], 1)
    scene = {
        "means": unit * distance,
        "quats": torch.randn(n, 4, generator=g),
        "scales": (0.01 + 0.05 * torch.rand(n, 3, generator=g)) * distance,
        "opacities": 0.2 + 0.7 * torch.rand(n, generator=g),
        "sh0": torch.rand(n, 1, 3, generator=g) - 0.3,
        "shN": 0.2 * (torch.rand(n, 15, 3, generator=g) - 0.5),
    }
    return {k: v.to(device) for k, v in scene.items()}


def camera(distance: float) -> tuple[Tensor, Tensor]:
    angle = torch.tensor(0.05)
    viewmat = torch.eye(4)
    viewmat[0, 0] = viewmat[2, 2] = angle.cos()
    viewmat[0, 2], viewmat[2, 0] = angle.sin(), -angle.sin()
    viewmat[:3, 3] = torch.tensor([0.02, -0.03, 0.05]) * distance
    return viewmat, torch.tensor([[50.0, 0, WIDTH / 2], [0, 52.0, HEIGHT / 2], [0, 0, 1]])


def axis(quats: Tensor, viewmat: Tensor) -> Tensor:
    """The third axis of every Gaussian in the camera's frame `[N, 3]`: a normal, for flat ones."""
    return ref.quat_to_rotmat(quats)[:, :, 2] @ viewmat[:3, :3].T


def losses(out: dict[str, Tensor]) -> dict[str, Tensor]:
    """One loss per kind of output, plus the ones hooks build from several."""
    w = pixel_weights().to(out["alpha"])
    expected = torch.where(out["alpha"] > 1e-3, out["depth"] / out["alpha"].clamp_min(1e-3), 0.0)
    return {
        "image": (out["image"] * w[..., None]).sum(),
        "alpha": (out["alpha"] * w).sum(),
        "depth": (out["depth"] * w).sum(),
        "expected": (expected * w).sum(),
        "normal": (out["normal"] * torch.stack([w, w.flip(0), w.flip(1)], dim=-1)).sum(),
        "all": (expected * w).sum() + (out["image"] * w[..., None]).sum() + out["normal"].square().sum(),
    }


def render_kernels(
    scene: dict[str, Tensor], distance: float, extra: int
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    s = {k: v.clone().requires_grad_() for k, v in scene.items()}
    viewmat, K = (t.to(s["means"]) for t in camera(distance))
    s["viewmat"] = viewmat.requires_grad_()
    extras = {"normal": axis(s["quats"], s["viewmat"])}
    if extra:
        extras["more"] = torch.cat([s["scales"], s["means"], s["quats"]], dim=-1)[:, :extra] / distance
    args = (s["means"], s["quats"], s["scales"], s["opacities"], s["sh0"], s["shN"], s["viewmat"], K, WIDTH, HEIGHT)
    out = cuda.render(*args, depth=True, extras=extras)
    assert out.depth is not None
    assert out.image.shape == (HEIGHT, WIDTH, 3)
    s["means2d"] = out.means2d
    return s, {"image": out.image, "alpha": out.alpha, "depth": out.depth, **out.extras}


def render_reference(
    scene: dict[str, Tensor], distance: float, extra: int
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """The reference tier in float64, binned with the kernels' radii: both cut each Gaussian at alpha < 1/255."""
    viewmat, K = camera(distance)
    args = (scene["means"], scene["quats"], scene["scales"], viewmat.to(scene["means"]), K.to(scene["means"]))
    radii = cuda.project(*args, WIDTH, HEIGHT)[0].amax(dim=-1).long().cpu()
    s = {k: v.double().cpu().requires_grad_() for k, v in scene.items()}
    s["viewmat"] = viewmat = viewmat.double().requires_grad_()
    covars = ref.covariance_3d(s["scales"], s["quats"])
    proj = ref.project_pinhole(s["means"], covars, viewmat, K.double(), WIDTH, HEIGHT)
    dirs = s["means"] + viewmat[:3, :3].T @ viewmat[:3, 3]
    values = [ref.sh_to_color(3, dirs, torch.cat([s["sh0"], s["shN"]], dim=1))]
    values.append(axis(s["quats"], viewmat))
    if extra:
        values.append(torch.cat([s["scales"], s["means"], s["quats"]], dim=-1)[:, :extra] / distance)
    proj.means2d.retain_grad()
    s["means2d"] = proj.means2d
    packed = torch.cat(values, dim=-1)
    out = ref.rasterize(proj.means2d, proj.conics, packed, s["opacities"], proj.depths, radii, WIDTH, HEIGHT)
    images = {"image": out.image[..., :3], "alpha": out.alpha, "depth": out.depth, "normal": out.image[..., 3:6]}
    return s, images | ({"more": out.image[..., 6:]} if extra else {})


def render_errors(device: str, distance: float, extra: int = 0) -> dict[tuple[str, str], float]:
    """Errors of the images `(name, "value")` and of each input's gradient per loss `(loss, input)`."""
    scene = scene_3d(device, distance)
    out: dict[tuple[str, str], float] = {}
    s, images = render_kernels(scene, distance, extra)
    t, expected = render_reference(scene, distance, extra)
    assert images.keys() == expected.keys()
    for name, want in expected.items():
        out[name, "value"] = error(images[name], want)
    ours, theirs = losses(images), losses(expected)
    if extra:
        for images_, losses_ in ((images, ours), (expected, theirs)):
            losses_["more"] = (images_["more"] * pixel_weights().to(images_["more"])[..., None]).sum()
    for name, loss in ours.items():
        got = torch.autograd.grad(loss, list(s.values()), allow_unused=True, retain_graph=True)
        want = torch.autograd.grad(theirs[name], list(t.values()), allow_unused=True, retain_graph=True)
        for key, a, b in zip(s, got, want, strict=True):
            if b is None or not bool(b.any()):  # e.g. the colour of a loss on the depth
                assert a is None or not bool(a.any()), (name, key)
            else:
                out[name, key] = error(a, b)
    return out


@pytest.mark.parametrize("distance", [2.0, 100.0])
def test_render_and_its_gradients_match_the_reference(device: str, distance: float) -> None:
    errors = render_errors(device, distance)
    for loss in ("depth", "expected", "all"):
        assert {"means", "quats", "scales", "opacities", "viewmat", "means2d"} <= {k for n, k in errors if n == loss}
    assert {"sh0", "shN"} <= {k for n, k in errors if n == "all"}
    assert {k: e for k, e in errors.items() if not e < TOLERANCE} == {}


def test_what_does_not_fit_one_pass_takes_another(device: str) -> None:
    errors = render_errors(device, 2.0, extra=6)  # 3 + 1 + 3 + 6 channels
    assert {"means", "quats", "scales", "opacities"} <= {k for n, k in errors if n == "more"}
    assert {k: e for k, e in errors.items() if not e < TOLERANCE} == {}


def gsplat_scene(s: dict[str, Tensor]) -> tuple[Any, ...]:
    return s["means"], s["quats"], s["scales"], s["opacities"], s["sh0"][:, 0]


def gsplat_camera(device: str) -> tuple[Any, ...]:
    viewmat, K = camera(2.0)
    return viewmat[None].to(device), K[None].to(device)


@pytest.mark.parametrize("mode", ["RGB+D", "RGB+ED"])
@pytest.mark.parametrize("signals", [0, 3])
def test_gsplat_layer_matches_a_colour_pass_per_output(device: str, mode: Any, signals: int) -> None:
    """Colour, depth and extra signals of one pass against the colour kernel, run once for each of them."""
    render: Any = partial(compat.rasterization, width=WIDTH, height=HEIGHT, backend="cuda")
    extra = torch.rand(200, signals, generator=torch.Generator().manual_seed(5)).to(device) if signals else None
    behind = torch.tensor([[0.2, 0.5, 0.9]], device=device)
    view = gsplat_camera(device)
    seen = []
    for merged in (True, False):
        s = {k: v.requires_grad_() for k, v in scene_3d(device, 2.0).items()}
        args = gsplat_scene(s)
        if merged:
            image, _, meta = render(*args, *view, render_mode=mode, extra_signals=extra, backgrounds=behind)
            image = torch.cat([image, meta["render_extra_signals"]], dim=-1) if signals else image
        else:
            parts = [render(*args, *view, backgrounds=behind)[0]]
            parts.append(render(*args, *view, render_mode=mode.removeprefix("RGB+"))[0])
            if extra is not None:
                parts.append(render(*args[:4], extra, *view)[0])
            image = torch.cat(parts, dim=-1)
        (image.square() * pixel_weights().to(image)[..., None]).sum().backward()
        seen.append({"image": image, **{k: v.grad for k, v in s.items() if k != "shN"}})
    errors = {k: error(got, seen[1][k]) for k, got in seen[0].items()}
    assert {k: e for k, e in errors.items() if not e < 1e-4} == {}


# --------------------------------------------------------------------------------------------- the fused step


def terms(run: Run, view: View, names: tuple[str, ...], net: Tensor | None = None) -> dict[str, Tensor]:
    """Losses on what the step blends next to the colour, on their own or together."""
    g, extras = run.gaussians, {}
    if "normal" in names:
        extras["normal"] = axis(g.params["quats"], view.viewmat)
    if "value" in names:
        extras["value"] = (g.get("opacities") * g.params["means"][:, 0])[:, None]
    if "constant" in names:
        extras["constant"] = torch.linspace(0, 1, 2 * len(g), device=g.device).reshape(-1, 2)
    if net is not None:
        extras["learned"] = (g.get("means") * net).sum(dim=-1, keepdim=True).tanh()
    out = run.render(view, depth="depth" in names, extras=extras)
    assert out.extras.keys() == extras.keys()
    w = torch.rand(view.height, view.width, 1, generator=torch.Generator().manual_seed(9)).to(out.alpha)
    images = {"image": out.image, "alpha": out.alpha[..., None], **out.extras}
    if out.depth is not None:
        images["depth"] = out.depth[..., None]
    losses = {"photo": image_loss(out.image, view.image)}
    losses |= {name: (images[name] * w).mean() for name in (*names, *extras) if name != "params"}
    if "params" in names:
        losses["params"] = g.params["scales"].square().mean()
    if "normal" in names:  # on the values themselves too: their graph is walked twice
        losses["tilt"] = 0.1 * extras["normal"][:, 0].square().mean()
    return losses


def first_step(
    device: str, backend: str, names: tuple[str, ...], net: Tensor | None = None, *, absgrad: bool = False
) -> tuple[Run, dict[str, Tensor], float]:
    """One step at SH degree 2: Adam's first moment is a tenth of the gradient, before Adam hides its size."""
    scene, _ = synthetic_scene(n_gaussians=60, n_views=4, size=40)
    learn = [] if net is None else [torch.optim.SGD([net], lr=1.0)]
    run = Run(
        scene, strategy=DefaultStrategy(start=1000, absgrad=absgrad), learn=learn, steps=60, sh_degree=2,
        sh_degree_interval=1, device=device, backend=backend,
    )  # fmt: skip
    with torch.no_grad():
        g = torch.Generator().manual_seed(4)
        for name in ("quats", "scales", "shN"):
            param = run.gaussians.params[name]
            param.add_(0.3 * torch.randn(param.shape, generator=g).to(param))
    run.step = 2  # the active degree
    run.train(lambda run, view: terms(run, view, names, net), until=3)
    assert run.backend == backend
    loss = float(torch.stack(list(run.losses.values())).sum())
    return run, {k: 10 * run.optimizer.state[p]["exp_avg"] for k, p in run.gaussians.params.items()}, loss


@pytest.mark.parametrize("names", [("depth",), ("normal",), ("image", "depth"), ("value", "constant"), ALL_TERMS])
@pytest.mark.parametrize("absgrad", [False, True])
@pytest.mark.usefixtures("exact_moments")
def test_fused_gradients_match_the_composable_tier(device: str, names: tuple[str, ...], *, absgrad: bool) -> None:
    fused, got, loss = first_step(device, "fused", names, absgrad=absgrad)
    plain, want, expected = first_step(device, "cuda", names, absgrad=absgrad)
    assert loss == pytest.approx(expected, rel=1e-5)
    errors = {k: error(got[k], want[k]) for k in want}
    pulls = [next(v for k, v in run.gaussians.buffers.items() if k.endswith("grad.sum")) for run in (fused, plain)]
    errors["pull"] = error(*pulls)
    assert {k: e for k, e in errors.items() if not e < TOLERANCE} == {}
    _, bare, _ = first_step(device, "fused", (), absgrad=absgrad)
    assert error(got["means"], bare["means"]) > 0.01  # the terms do reach the parameters


def test_what_makes_the_extras_is_learned_too(device: str) -> None:
    """The gradient of an extra goes on to whatever it was computed from, not to the Gaussians alone."""
    nets, means = [], []
    for backend in ("fused", "cuda"):
        nets.append(torch.tensor([0.5, -0.2, 0.3], device=device, requires_grad=True))
        means.append(first_step(device, backend, ("depth",), nets[-1])[1]["means"])
    start = torch.tensor([0.5, -0.2, 0.3], device=device)
    assert error(nets[0] - start, nets[1] - start) < TOLERANCE
    assert error(means[0], means[1]) < TOLERANCE


# ----------------------------------------------------------------------------------- launches, without kernels


def test_colour_alone_keeps_its_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    scene = {k: v.requires_grad_() for k, v in scene_3d("cpu", 2.0, n=9).items()}
    viewmat, K = camera(2.0)
    fields = ("means", "quats", "scales", "opacities", "sh0", "shN")
    for extras, depth, names in (
        ({}, False, ["cs_raster_fwd_c3_t16", "cs_raster_bwd_c3_abs0"]),
        ({}, True, ["cs_raster_fwd_c4_t16", "cs_raster_bwd_c4_abs0"]),
        ({"e": torch.rand(9, 1)}, True, ["cs_raster_fwd_c8_t16", "cs_raster_bwd_c8_abs0"]),
        ({"e": torch.rand(9, 5)}, False, ["cs_raster_fwd_c8_t16", "cs_raster_bwd_c8_abs0"]),
        (  # nine channels take two passes, and autograd goes through the last one first
            {"e": torch.rand(9, 6)},
            False,
            ["cs_raster_fwd_c8_t16", "cs_raster_fwd_c3_t16", "cs_raster_bwd_c3_abs0", "cs_raster_bwd_c8_abs0"],
        ),
    ):
        fake.launched.clear()
        out = cuda.render(*(scene[k] for k in fields), viewmat, K, WIDTH, HEIGHT, depth=depth, extras=extras)
        out.image.sum().backward()
        assert [n for n in fake.launched if "raster" in n] == names
        assert {k: v.shape[-1] for k, v in out.extras.items()} == {k: v.shape[1] for k, v in extras.items()}


@pytest.mark.parametrize(
    ("mode", "signals", "kernel"),
    [("RGB", 0, "c3"), ("D", 0, "c3"), ("RGB+D", 0, "c4"), ("RGB+ED", 0, "c4"), ("RGB+ED", 4, "c8"), ("ED", 3, "c4")],
)
def test_gsplat_layer_takes_one_pass_per_camera(
    monkeypatch: pytest.MonkeyPatch, mode: Any, signals: int, kernel: str
) -> None:
    fake = FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    s = scene_3d("cpu", 2.0, n=9)
    images, _, _ = compat.rasterization(
        *gsplat_scene(s), *gsplat_camera("cpu"), width=WIDTH, height=HEIGHT, render_mode=mode, backend="cuda",
        extra_signals=torch.rand(9, signals) if signals else None,
        backgrounds=torch.rand(1, 3) if "RGB" in mode else None,
    )  # fmt: skip
    assert images.shape == (1, HEIGHT, WIDTH, 3 * ("RGB" in mode) + ("D" in mode))
    assert [n for n in fake.launched if "raster" in n] == [f"cs_raster_fwd_{kernel}_t16"]


def test_original_layer_takes_one_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeKernels()
    monkeypatch.setattr(cuda, "launch", fake)
    monkeypatch.setattr(original, "uses_kernels", lambda _: True)
    s = scene_3d("cpu", 2.0, n=9)
    P = torch.diag(torch.tensor([2.0, 2.0, 1.0, 0.0]))
    P[2, 3], P[3, 2] = -0.01, 1.0
    settings = original.GaussianRasterizationSettings(
        image_height=HEIGHT, image_width=WIDTH, tanfovx=0.5, tanfovy=0.5, bg=torch.zeros(3), scale_modifier=1.0,
        viewmatrix=torch.eye(4), projmatrix=P.T, sh_degree=3, campos=torch.zeros(3), prefiltered=False, debug=False,
    )  # fmt: skip
    out = original.GaussianRasterizer(settings).render(
        means3D=s["means"], means2D=None, opacities=s["opacities"][:, None], scales=s["scales"], rotations=s["quats"],
        shs=torch.cat([s["sh0"], s["shN"]], dim=1), depth=True, extras={"features": torch.rand(9, 4)},
    )  # fmt: skip
    assert out.depth is not None
    assert out.extras["features"].shape == (HEIGHT, WIDTH, 4)
    assert [n for n in fake.launched if "raster" in n] == ["cs_raster_fwd_c8_t16"]


def test_what_a_pass_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda, "launch", FakeKernels())
    with pytest.raises(ValueError, match="at most 8 channels, got 9"):
        cuda.raster_width(9)
    g = from_points(torch.rand(5, 3), torch.rand(5, 3), sh_degree=1)
    step, view = FusedStep(g, g.optimizer()), (torch.eye(4), torch.eye(3), 32, 32)
    with pytest.raises(ValueError, match="at most 8 channels, got 10"):
        step.forward(*view, sh_degree=0, background=None, depth=True, extras={"e": torch.rand(5, 6)})
    with pytest.raises(ValueError, match="e must have shape"):
        step.forward(*view, sh_degree=0, background=None, extras={"e": torch.rand(5)})

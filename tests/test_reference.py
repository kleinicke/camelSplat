"""The reference tier against closed forms, its own invariances and finite differences."""

import math

import pytest
import torch

from camelsplat.ops import reference as ref

F64 = torch.float64


def _some(t: torch.Tensor | None) -> torch.Tensor:
    assert t is not None
    return t


def _camera(size: int = 16, focal: float = 20.0) -> tuple[torch.Tensor, torch.Tensor]:
    K = torch.tensor([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]], dtype=F64)
    return torch.eye(4, dtype=F64), K


def _random_scene(n: int, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "means": torch.cat(
            [torch.rand(n, 2, generator=g, dtype=F64) - 0.5, 2 + torch.rand(n, 1, generator=g, dtype=F64)], 1
        ),
        "quats": torch.rand(n, 4, generator=g, dtype=F64) - 0.5,
        "scales": 0.05 + 0.15 * torch.rand(n, 3, generator=g, dtype=F64),
        "opacities": 0.2 + 0.7 * torch.rand(n, generator=g, dtype=F64),
        "colors": torch.rand(n, 3, generator=g, dtype=F64),
    }


def test_rotation_matrices_are_rotations() -> None:
    R = ref.quat_to_rotmat(torch.randn(20, 4, dtype=F64, generator=torch.Generator().manual_seed(0)))
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3, dtype=F64).expand(20, 3, 3), atol=1e-12)
    assert torch.allclose(torch.linalg.det(R), torch.ones(20, dtype=F64))


def test_sh_basis_is_orthonormal() -> None:
    # Fibonacci lattice: an even quadrature of the sphere.
    n = 20000
    i = torch.arange(n, dtype=F64) + 0.5
    z = 1 - 2 * i / n
    phi = math.pi * (1 + 5**0.5) * i
    r = torch.sqrt(1 - z * z)
    dirs = torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], dim=-1)
    basis = ref.sh_basis(3, dirs)
    gram = 4 * math.pi * basis.T @ basis / n
    assert torch.allclose(gram, torch.eye(16, dtype=F64), atol=2e-3)


def test_sh_degree_zero_is_constant_colour() -> None:
    coeffs = torch.tensor([[[0.3, -0.2, 1.0]]], dtype=F64)
    color = ref.sh_to_color(0, torch.tensor([[0.0, 0.0, 2.0]], dtype=F64), coeffs)
    assert torch.allclose(color, coeffs[:, 0] / (2 * math.sqrt(math.pi)) + 0.5)


def test_single_gaussian_matches_closed_form() -> None:
    size, focal, depth, scale, opacity = 16, 20.0, 4.0, 0.3, 0.8
    viewmat, K = _camera(size, focal)
    out = ref.render(
        torch.tensor([[0.0, 0.0, depth]], dtype=F64),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=F64),
        torch.full((1, 3), scale, dtype=F64),
        torch.tensor([opacity], dtype=F64),
        torch.tensor([[1.0, 0.5, 0.25]], dtype=F64),
        viewmat,
        K,
        size,
        size,
    )
    variance = (focal * scale / depth) ** 2 + 0.3
    coords = torch.arange(size, dtype=F64) + 0.5 - size / 2
    r2 = coords[:, None] ** 2 + coords[None, :] ** 2
    alpha = opacity * torch.exp(-0.5 * r2 / variance)
    alpha = torch.where(alpha >= ref.ALPHA_MIN, alpha, 0.0)
    assert torch.allclose(out.alpha, alpha, atol=1e-12)
    assert torch.allclose(out.image, alpha[..., None] * torch.tensor([1.0, 0.5, 0.25], dtype=F64), atol=1e-12)
    assert torch.allclose(_some(out.depth), alpha * depth, atol=1e-12)
    assert _some(out.max_weight)[0] == pytest.approx(float(alpha.max()))
    assert _some(out.contribution)[0] == pytest.approx(float(alpha.sum()))


def test_blending_is_front_to_back() -> None:
    size = 8
    viewmat, K = _camera(size, 10.0)
    means = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 3.0]], dtype=F64)
    quats = torch.tensor([[1.0, 0, 0, 0]], dtype=F64).expand(2, 4)
    scales = torch.full((2, 3), 5.0, dtype=F64)  # large: alpha is about the opacity over the whole image
    opacities = torch.tensor([0.6, 0.9], dtype=F64)
    colors = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], dtype=F64)
    out = ref.render(means, quats, scales, opacities, colors, viewmat, K, size, size)
    a_near, a_far = _some(out.max_weight)[0], _some(out.max_weight)[1]
    centre = out.image[size // 2, size // 2]
    assert centre[0] == pytest.approx(0.6, abs=2e-3)
    assert centre[1] == pytest.approx(0.9 * (1 - 0.6), abs=2e-3)
    assert a_near > a_far


def test_result_does_not_depend_on_tiling() -> None:
    s = _random_scene(40)
    viewmat, K = _camera(40, 45.0)
    base = ref.render(s["means"], s["quats"], s["scales"], s["opacities"], s["colors"], viewmat, K, 40, 33)
    assert base.image.shape == (33, 40, 3)
    for tile_size, max_elements in ((8, 1 << 24), (16, 3000), (5, 1 << 12), (64, 1 << 24)):
        out = ref.render(
            s["means"], s["quats"], s["scales"], s["opacities"], s["colors"], viewmat, K, 40, 33,
            tile_size=tile_size, max_elements=max_elements,
        )  # fmt: skip
        for name in ("image", "alpha", "depth", "max_weight", "contribution"):
            assert torch.allclose(getattr(out, name), getattr(base, name), atol=1e-11), (tile_size, name)


def test_culled_gaussians_do_not_render() -> None:
    viewmat, K = _camera()
    means = torch.tensor([[0.0, 0.0, -2.0], [50.0, 0.0, 2.0]], dtype=F64)  # behind the camera, far off screen
    out = ref.render(
        means, torch.tensor([[1.0, 0, 0, 0]], dtype=F64).expand(2, 4), torch.full((2, 3), 0.1, dtype=F64),
        torch.full((2,), 0.9, dtype=F64), torch.ones(2, 3, dtype=F64), viewmat, K, 16, 16,
        background=torch.tensor([0.1, 0.2, 0.3], dtype=F64),
    )  # fmt: skip
    assert torch.equal(out.radii, torch.zeros(2, dtype=torch.int64))
    assert torch.allclose(out.image, torch.tensor([0.1, 0.2, 0.3], dtype=F64).expand(16, 16, 3))


def test_gradients_match_finite_differences() -> None:
    s = {k: v.requires_grad_() for k, v in _random_scene(5, seed=1).items()}
    viewmat, K = _camera(10, 12.0)
    sh = (0.3 * torch.randn(5, 4, 3, dtype=F64, generator=torch.Generator().manual_seed(2))).requires_grad_()

    def f(
        means: torch.Tensor, quats: torch.Tensor, scales: torch.Tensor, opacities: torch.Tensor, sh: torch.Tensor
    ) -> torch.Tensor:
        out = ref.render(means, quats, scales, opacities, sh, viewmat, K, 10, 10, sh_degree=1, antialiased=True)
        return torch.cat([out.image.reshape(-1), out.alpha.reshape(-1), _some(out.depth).reshape(-1)])

    assert torch.autograd.gradcheck(f, (s["means"], s["quats"], s["scales"], s["opacities"], sh), eps=1e-7, atol=1e-5)


@pytest.mark.mps
def test_mps_matches_cpu() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("no MPS device")
    s = {k: v.float() for k, v in _random_scene(60).items()}
    viewmat, K = (t.float() for t in _camera(48, 50.0))
    cpu = ref.render(s["means"], s["quats"], s["scales"], s["opacities"], s["colors"], viewmat, K, 48, 48)
    m = {k: v.to("mps") for k, v in s.items()}
    mps = ref.render(
        m["means"], m["quats"], m["scales"], m["opacities"], m["colors"], viewmat.to("mps"), K.to("mps"), 48, 48
    )
    assert torch.allclose(mps.image.cpu(), cpu.image, atol=1e-4)
    assert torch.allclose(_some(mps.contribution).cpu(), _some(cpu.contribution), rtol=1e-3, atol=1e-3)

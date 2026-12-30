"""SPZ export: the file reads back to the same scene within the format's quantisation."""

from pathlib import Path

import pytest
import torch

from camelsplat.cli import main
from camelsplat.io import load
from camelsplat.io.ply import save_ply
from camelsplat.io.sog import load_sog
from camelsplat.io.spz import _SH_FLIP, load_spz, save_spz
from camelsplat.ops.reference import sh_basis
from camelsplat.scene.gaussians import SCHEMA_3DGS, Gaussians


def test_sh_flip_matches_the_turn_about_x() -> None:
    dirs = torch.nn.functional.normalize(torch.randn(50, 3, dtype=torch.float64), dim=-1)
    turned = dirs * torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)
    basis, basis_turned = sh_basis(3, dirs), sh_basis(3, turned)
    assert torch.allclose(basis_turned[:, 1:], basis[:, 1:] * torch.from_numpy(_SH_FLIP).double())


def test_round_trip(tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(0)
    n = 500
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    params = {
        "means": torch.randn(n, 3, generator=g) * 3,
        "scales": torch.rand(n, 3, generator=g) * 6 - 7,
        "quats": quats,
        "opacities": torch.randn(n, generator=g) * 2,
        "sh0": torch.randn(n, 1, 3, generator=g) * 0.8,
        "shN": torch.randn(n, 15, 3, generator=g) * 0.2,
    }
    path = tmp_path / "scene.spz"
    save_spz(Gaussians(params, SCHEMA_3DGS), path)
    back = load_spz(path).params
    assert path.stat().st_size < n * 64  # the PLY needs 248 bytes per point at degree 3
    assert (back["means"] - params["means"]).abs().max() < 1 / 4096
    assert (back["scales"] - params["scales"]).abs().max() <= 1 / 32 + 1e-6
    assert (back["sh0"] - params["sh0"]).abs().max() < 0.5 / (0.15 * 255) + 1e-6
    sig = torch.sigmoid
    assert (sig(back["opacities"]) - sig(params["opacities"])).abs().max() < 0.5 / 255 + 1e-6
    dot = (back["quats"] * quats).sum(-1).abs()  # q and -q are the same rotation
    assert dot.min() > 0.999
    assert (back["shN"] - params["shN"]).abs().max() < 1 / 16 + 1 / 256 + 1e-6


def test_a_newer_version_is_named(tmp_path: Path) -> None:
    (tmp_path / "new.spz").write_bytes(b"NGSP" + (4).to_bytes(4, "little") + bytes(24))
    with pytest.raises(ValueError, match=r"new.spz: SPZ version 4 cannot be read; versions 2 and 3 can"):
        load(tmp_path / "new.spz")


def test_positions_far_out_do_not_wrap(tmp_path: Path) -> None:
    """24 bits with 12 of them behind the point end at 2048; a scene in millimetres or metres goes further."""
    n = 8
    params = {
        "means": torch.linspace(-30_000.0, 30_000.0, n)[:, None].expand(n, 3).clone(),
        "scales": torch.zeros(n, 3),
        "quats": torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
        "opacities": torch.zeros(n),
        "sh0": torch.zeros(n, 1, 3),
        "shN": torch.zeros(n, 0, 3),
    }
    save_spz(Gaussians(params, SCHEMA_3DGS), tmp_path / "far.spz")
    back = load_spz(tmp_path / "far.spz").params["means"]
    assert torch.allclose(back, params["means"], atol=0.01)


def test_cli_convert(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    n = 64
    params = {
        "means": torch.randn(n, 3),
        "scales": torch.full((n, 3), -3.0),
        "quats": torch.nn.functional.normalize(torch.randn(n, 4), dim=-1),
        "opacities": torch.zeros(n),
        "sh0": torch.zeros(n, 1, 3),
        "shN": torch.zeros(n, 3, 3),
    }
    save_ply(Gaussians(params, SCHEMA_3DGS), tmp_path / "a.ply")
    main(["convert", str(tmp_path / "a.ply"), str(tmp_path / "a.spz")])
    assert "64 Gaussians" in capsys.readouterr().out
    assert len(load_spz(tmp_path / "a.spz")) == n
    main(["convert", str(tmp_path / "a.spz"), str(tmp_path / "a.sog")])
    assert len(load_sog(tmp_path / "a.sog")) == n

"""SOG export: the file reads back to the same scene within the format's quantisation."""

import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from camelsplat.io import sog
from camelsplat.io.sog import _morton, load_sog, save_sog
from camelsplat.scene.gaussians import SCHEMA_3DGS, Gaussians


def test_round_trip(tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(0)
    n = 700
    params = {
        "means": torch.randn(n, 3, generator=g) * 3,
        "scales": torch.rand(n, 3, generator=g) * 6 - 7,
        "quats": torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1),
        "opacities": torch.randn(n, generator=g) * 2,
        "sh0": torch.randn(n, 1, 3, generator=g) * 0.8,
        "shN": torch.randn(n, 8, 3, generator=g) * 0.2,
    }
    path = tmp_path / "scene.sog"
    save_sog(Gaussians(params, SCHEMA_3DGS), path, palette=n)
    back = load_sog(path).params
    order = _morton(params["means"])
    ref = {k: v[order] for k, v in params.items()}
    assert (back["means"] - ref["means"]).abs().max() < 2e-3
    assert (back["scales"] - ref["scales"]).abs().max() < 0.05
    assert (back["sh0"] - ref["sh0"]).abs().max() < 0.02
    assert (torch.sigmoid(back["opacities"]) - torch.sigmoid(ref["opacities"])).abs().max() < 0.01
    assert (back["quats"] * ref["quats"]).sum(-1).abs().min() > 0.999
    assert (back["shN"] - ref["shN"]).abs().mean() < 0.005


def _pixels(path: Path, name: str) -> np.ndarray:
    with zipfile.ZipFile(path) as archive, Image.open(io.BytesIO(archive.read(name))) as image:
        return np.asarray(image.convert("RGBA")).reshape(-1, 4).astype(int)


def test_the_file_is_what_the_description_says(tmp_path: Path) -> None:
    """Read with the formulas of version 2, not with our reader: SuperSplat has to open it."""
    quats = [[1.0, 0, 0, 0], [0.1, -0.7, 0.5, 0.5], [0, 0.7, 0.7, 0], [0.2, 0.1, -0.3, -0.9], [0, 0, 1.0, 0]]
    opacities = [0.02, 0.25, 0.5, 0.75, 0.999]
    n = len(quats)
    params = {
        "means": torch.arange(n * 3.0).reshape(n, 3),  # they lie along the curve in this order
        "scales": torch.zeros(n, 3),
        "quats": torch.tensor(quats),
        "opacities": torch.logit(torch.tensor(opacities)),
        "sh0": torch.zeros(n, 1, 3),
        "shN": torch.randn(n, 15, 3),
    }
    save_sog(Gaussians(params, SCHEMA_3DGS), tmp_path / "a.sog", palette=n)
    with zipfile.ZipFile(tmp_path / "a.sog") as archive:
        assert json.loads(archive.read("meta.json"))["version"] == 2
    for (*three, mode), quat in zip(_pixels(tmp_path / "a.sog", "quats.webp")[:n], quats, strict=True):
        got = [(c / 255 - 0.5) * 2 / math.sqrt(2) for c in three]
        got.insert(mode - 252, math.sqrt(max(0, 1 - sum(c * c for c in got))))
        assert abs(np.dot(got, quat) / np.linalg.norm(quat)) > 0.9999
    assert _pixels(tmp_path / "a.sog", "sh0.webp")[:n, 3] / 255 == pytest.approx(opacities, abs=0.002)
    labels = _pixels(tmp_path / "a.sog", "shN_labels.webp")[:n, :3]
    assert sorted(labels.tolist()) == [[i, 0, 0] for i in range(n)]


def test_version_3_can_be_read(tmp_path: Path) -> None:
    """The newer version keeps rotations and opacities in another form."""
    sizes = {"means": (1, 3), "scales": (1, 3), "quats": (1, 4), "opacities": (1,), "sh0": (1, 1, 3), "shN": (1, 0, 3)}
    save_sog(Gaussians({name: torch.ones(size) for name, size in sizes.items()}, SCHEMA_3DGS), tmp_path / "2.sog")
    with zipfile.ZipFile(tmp_path / "2.sog") as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    files["meta.json"] = json.dumps(json.loads(files["meta.json"]) | {"version": 3}).encode()
    half = 0.4  # of the angle of a turn about the axis (0, 0, 1)
    turn = [128, 128, round(half / (math.pi / 2) * 127 + 128)]
    files["quats.webp"] = sog._webp(np.array([turn], dtype=np.uint8), 4, 1)
    files["sh0.webp"] = sog._webp(np.array([[0, 0, 0, round(204 * math.sqrt(0.3))]], dtype=np.uint8), 4, 1)
    sog._bundle(tmp_path / "3.sog", files)
    back = load_sog(tmp_path / "3.sog")
    assert back.get("quats")[0].tolist() == pytest.approx([math.cos(half), 0, 0, math.sin(half)], abs=0.01)
    assert float(back.get("opacities")[0]) == pytest.approx(0.3, abs=0.005)
    sog._bundle(tmp_path / "4.sog", files | {"meta.json": b'{"version": 4}'})
    with pytest.raises(ValueError, match="SOG version 4; readable are 2 and 3"):
        load_sog(tmp_path / "4.sog")


def test_two_exports_are_the_same_file_and_leave_the_random_state_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = 300
    sizes = {"means": (n, 3), "scales": (n, 3), "quats": (n, 4), "opacities": (n,), "sh0": (n, 1, 3), "shN": (n, 3, 3)}
    scene = Gaussians({name: torch.randn(size) for name, size in sizes.items()}, SCHEMA_3DGS)
    state = torch.get_rng_state()
    save_sog(scene, tmp_path / "a.sog")
    assert torch.equal(torch.get_rng_state(), state)
    monkeypatch.setattr("time.time", lambda: 2e9)  # another day
    save_sog(scene, tmp_path / "b.sog")
    assert (tmp_path / "a.sog").read_bytes() == (tmp_path / "b.sog").read_bytes()


def test_a_few_large_gaussians_keep_their_size() -> None:
    """One value in 10,000 far from the others: a background Gaussian that is rounded badly shows in every image."""
    scales = torch.randn(30000, generator=torch.Generator().manual_seed(2)) - 5
    scales[::10000] = torch.tensor([3.0, 1.5, 2.2])
    book, index = sog._codebook(scales)
    assert (torch.from_numpy(book[index]) - scales).abs().max() < 0.03


def test_a_palette_fitted_in_parts_is_about_as_good_as_a_whole_one(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(1)
    vectors = torch.randn(40, 9, generator=g)[torch.randint(40, (3000,), generator=g)]
    vectors += 0.3 * torch.randn(3000, 9, generator=g)

    def error(size: int) -> float:
        centres, entries = sog._palette(vectors, size, 10, 0)
        assert centres.shape == (size, 9)
        return float((vectors - centres[entries]).square().sum(1).mean())

    whole = error(200)
    monkeypatch.setattr(sog, "_PART", 30)
    monkeypatch.setattr(sog, "_COARSE", 40)
    assert error(200) < 1.15 * whole
    assert error(3000) < 1e-9  # an entry for each

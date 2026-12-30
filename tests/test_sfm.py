"""Structure from motion through pycolmap, on a rendered textured scene."""

import importlib.util
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from camelsplat.cli import main
from camelsplat.data import sfm
from camelsplat.data._colmap_worker import turn_up, upright
from camelsplat.data.colmap import load_colmap
from camelsplat.data.sfm import reconstruct
from camelsplat.data.view import se3_exp

SIZE, FOCAL, VIEWS = (240, 180), 220.0, 6


def _rotation(turn: float, pitch: float, roll: float) -> np.ndarray:
    """World to camera of a photographer who turned round, looked down and tilted the camera; -y is up."""
    a, b, c = turn, pitch, roll
    heading = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    down = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    tilt = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return tilt @ down @ heading


@pytest.mark.parametrize(
    ("rolls", "round_", "quarters", "settled"),
    [
        ([0], 2 * np.pi, 0, True),
        ([0, 0, 90, -90, 90], 2 * np.pi, 0, True),  # more photos on their side than upright
        ([0, 0, 0, 90, 35, -60], 2 * np.pi, 0, True),  # a third held anyhow
        ([0], 1.5, 0, True),  # an object, from one side
        ([0], 0.0, 0, False),  # every photo in one direction
        ([90], 2 * np.pi, 0, False),  # which side is up?
        ([-90], 2 * np.pi, 1, True),  # a phone has noted it
        ([180, 180, 180, -90], 2 * np.pi, 2, True),
    ],
)
def test_the_cameras_tell_which_way_is_up(rolls: list[float], round_: float, quarters: int, *, settled: bool) -> None:
    rng = np.random.default_rng(0)
    turns, pitches, errors = np.linspace(0, round_, 60), rng.uniform(-0.2, 0.6, 60), 0.035 * rng.standard_normal(60)
    rolled = np.radians(np.resize(rolls, 60)) + errors
    photos = np.stack([_rotation(turns[i], pitches[i], rolled[i]) for i in range(60)])
    world = _rotation(0.7, 2.0, -1.1)  # where COLMAP put it
    up = upright(photos @ world.T, [quarters] * 60)
    assert (up is not None) == settled
    if up is not None:
        assert up @ world @ (0, -1, 0) > np.cos(np.radians(2))


@pytest.mark.parametrize("up", [(0, -1, 0), (0, 1, 0), (0.6, 0, -0.8), (0.6, -0.8, 0)])
def test_the_world_is_turned_so_that_up_is_minus_y(up: tuple[float, float, float]) -> None:
    turn = se3_exp(torch.tensor([0.0, 0.0, 0.0, *turn_up(np.array(up, float))], dtype=torch.float64))[:3, :3]
    assert np.allclose(turn.numpy() @ up, (0, -1, 0), atol=1e-6)


def test_the_note_of_a_phone_is_read(tmp_path: Path) -> None:
    note = Image.Exif()
    note[0x0112] = 6
    Image.new("RGB", (8, 6)).save(tmp_path / "turned.jpg", exif=note)
    Image.new("RGB", (8, 6)).save(tmp_path / "upright.jpg")
    assert sfm._look(tmp_path, ["turned.jpg", "upright.jpg"]) == ({(8, 6)}, {"turned.jpg": 1, "upright.jpg": 0})


def _photos(folder: Path, views: int = VIEWS) -> np.ndarray:
    """Views of two textured planes at different depths from a sideways moving camera; returns the camera centres."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    texture = Image.fromarray(rng.integers(0, 255, (96, 160, 3), dtype=np.uint8))
    near, far = (np.asarray(texture.resize((1600, 960), Image.Resampling.BICUBIC)) for _ in range(2))
    far = far[::-1, ::-1]
    w, h = SIZE
    v, u = np.mgrid[0:h, 0:w] + 0.5
    centres = np.stack([np.linspace(-0.5, 0.5, views), 0.1 * np.sin(np.arange(views)), np.zeros(views)], axis=1)
    for i, c in enumerate(centres):
        image = np.zeros((h, w, 3), np.uint8)
        for depth, plane, top in ((4.0, far, False), (2.5, near, True)):
            x, y = (u - w / 2) / FOCAL * depth + c[0], (v - h / 2) / FOCAL * depth + c[1]
            column, row = (x * 320 + 800).astype(int) % 1600, (y * 320 + 480).astype(int) % 960
            seen = (y > 0) if top else np.ones_like(y, bool)
            image[seen] = plane[row, column][seen]
        Image.fromarray(image).save(folder / f"{i:02d}.png")
    return centres


# Looked up, not imported: pycolmap and PyTorch cannot share a process on macOS.
@pytest.mark.skipif(importlib.util.find_spec("pycolmap") is None, reason="needs pycolmap")
@pytest.mark.parametrize("mapper", ["incremental", "global"])
def test_reconstruct_recovers_the_cameras(tmp_path: Path, mapper: str) -> None:
    centres = _photos(tmp_path / "images")
    result = reconstruct(tmp_path / "images", tmp_path / "sparse/0", mapper=mapper, undistorted=tmp_path / "pinhole")
    assert len(result.registered) == VIEWS
    assert result.missing == []
    assert result.reprojection_error < 1.0
    scene = load_colmap(tmp_path / "pinhole")
    assert scene.points is not None
    assert len(scene.points) == result.points
    found = np.linalg.inv(scene.viewmats.double().numpy())[:, :3, 3]
    # Equal up to a similarity: compare the distances between cameras, scaled to the same mean.
    spread, true_spread = (np.linalg.norm(c[:, None] - c[None], axis=-1) for c in (found, centres))
    np.testing.assert_allclose(spread / spread.mean(), true_spread / true_spread.mean(), atol=0.05)


@pytest.mark.skipif(importlib.util.find_spec("pycolmap") is None, reason="needs pycolmap")
def test_train_starts_from_a_folder_of_photos(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _photos(tmp_path / "photos")
    command = ["train", str(tmp_path / "photos"), "--steps", "2", "--device", "cpu", "--out", str(tmp_path / "out")]
    main(command)
    assert f"placed {VIEWS} of {VIEWS}" in caplog.text
    result = json.loads((tmp_path / "out/result.json").read_text())
    assert result["scene"] == "photos"
    assert "psnr" in result["metrics"]
    main([*command, "--all-photos"])  # reuses the cameras, holds no photo back
    assert f"using the cameras of {VIEWS} photos in" in caplog.text
    assert json.loads((tmp_path / "out/result.json").read_text())["metrics"] == {}


@pytest.mark.skipif(importlib.util.find_spec("pycolmap") is None, reason="needs pycolmap")
def test_undistorted_images_are_scaled_to_the_maximum_size(tmp_path: Path) -> None:
    _photos(tmp_path / "images", views=10)
    reconstruct(tmp_path / "images", tmp_path / "colmap/0", undistorted=tmp_path / "small", max_size=120)
    model = struct.unpack("<Qii", (tmp_path / "colmap/0/cameras.bin").read_bytes()[:16])[2]
    assert model == 4  # OPENCV, and what is trained on has no distortion: it would not load
    assert max(load_colmap(tmp_path / "small").sizes[0]) == 120


@pytest.mark.parametrize(
    ("photos", "options", "model"),
    [
        (10, {}, "OPENCV"),
        (9, {}, "SIMPLE_RADIAL"),
        (10, {"shared_intrinsics": False}, "SIMPLE_RADIAL"),  # one photo per camera
        (10, {"camera_model": "PINHOLE"}, "PINHOLE"),
    ],
)
def test_the_lens_model_follows_the_photos_per_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photos: int, options: dict[str, Any], model: str
) -> None:
    jobs = []

    def note(command: list[str], **_: object) -> SimpleNamespace:
        jobs.append(json.loads(Path(command[-1]).read_text()))
        Path(command[-1]).with_name("result.json").write_text('{"registered": []}')
        return SimpleNamespace(returncode=0)

    for i in range(photos):
        Image.new("RGB", (8, 6)).save(tmp_path / f"{i}.png")
    monkeypatch.setattr(sfm.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(sfm.subprocess, "run", note)
    with pytest.raises(ValueError, match="belong together"):
        reconstruct(tmp_path, tmp_path / "sparse/0", **options)
    assert jobs[0]["camera_model"] == model


def test_photos_that_do_not_belong_together_are_one_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _photos(tmp_path / "photos")

    def nothing_found(command: list[str], **_: object) -> SimpleNamespace:
        Path(command[-1]).with_name("result.json").write_text('{"registered": []}')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sfm.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(sfm.subprocess, "run", nothing_found)
    with pytest.raises(SystemExit, match=r"COLMAP found no two photos in .* that belong together: it needs"):
        main(["train", str(tmp_path / "photos"), "--device", "cpu", "--out", str(tmp_path / "out")])


def test_reconstruct_refuses_bad_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="matching must be"):
        reconstruct(tmp_path, tmp_path / "sparse/0", matching="spatial")
    with pytest.raises(ValueError, match="at least two"):
        reconstruct(tmp_path, tmp_path / "sparse/0")


def test_poses_names_the_extra_when_pycolmap_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _photos(tmp_path / "scene" / "images")
    monkeypatch.setattr(sfm.importlib.util, "find_spec", lambda _: None)
    for folder in ("scene", "scene/images"):  # a scene directory, or the photos themselves, as `train` takes them
        with pytest.raises(SystemExit, match=r"camelsplat\[poses\]"):
            main(["poses", str(tmp_path / folder)])

"""COLMAP reading and PLY round trips."""

import logging
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from camelsplat import cli
from camelsplat.data import colmap
from camelsplat.data import load as opening
from camelsplat.data.colmap import load_colmap
from camelsplat.data.load import load_scene
from camelsplat.data.scene import _eight_bits, split_every_nth
from camelsplat.data.sfm import Reconstruction, _look
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.io import load, save
from camelsplat.io.ply import load_ply, save_ply
from camelsplat.render import render
from camelsplat.scene.gaussians import from_points


def _write_colmap(root: Path, *, distortion: float = 0.0) -> None:
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    (root / "images").mkdir()
    with (sparse / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", 2))
        f.write(struct.pack("<iiQQ4d", 1, 1, 40, 20, 30.0, 31.0, 20.0, 10.0))  # PINHOLE
        f.write(struct.pack("<iiQQ4d", 2, 2, 40, 20, 25.0, 20.0, 10.0, distortion))  # SIMPLE_RADIAL
    with (sparse / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 2))
        # Written out of name order; the half-size image b.png tests the intrinsics rescaling.
        f.write(struct.pack("<i7di", 7, 0.5, 0.5, 0.5, 0.5, 1.0, 2.0, 3.0, 2) + b"b.png\x00")
        f.write(struct.pack("<Q", 1) + struct.pack("<ddq", 1.0, 2.0, -1))
        f.write(struct.pack("<i7di", 3, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 1) + b"a.png\x00")
        f.write(struct.pack("<Q", 0))
    with (sparse / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", 2))
        f.write(
            struct.pack("<Q3d3Bd", 1, 0.1, 0.2, 0.3, 255, 0, 51, 0.5) + struct.pack("<Q", 1) + struct.pack("<ii", 3, 0)
        )
        f.write(struct.pack("<Q3d3Bd", 2, 1.0, 2.0, 3.0, 0, 255, 0, 0.5) + struct.pack("<Q", 0))
    Image.fromarray(np.full((20, 40, 3), 255, np.uint8)).save(root / "images" / "a.png")
    Image.fromarray(np.zeros((10, 20, 3), np.uint8)).save(root / "images" / "b.png")


def test_load_colmap(tmp_path: Path) -> None:
    _write_colmap(tmp_path)
    scene = load_colmap(tmp_path)
    assert scene.names == ["a.png", "b.png"]
    assert scene.sizes == [(40, 20), (20, 10)]
    assert torch.allclose(scene.Ks[0], torch.tensor([[30.0, 0, 20], [0, 31, 10], [0, 0, 1]]))
    assert torch.allclose(scene.Ks[1], torch.tensor([[12.5, 0, 10], [0, 12.5, 5], [0, 0, 1]]))
    assert torch.allclose(scene.viewmats[0], torch.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 4], [0, 0, 0, 1]]))
    # Quaternion (0.5, 0.5, 0.5, 0.5) is the rotation x -> y -> z -> x.
    assert torch.allclose(scene.viewmats[1][:3, :3], torch.tensor([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]), atol=1e-6)
    assert torch.allclose(scene.viewmats[1][:3, 3], torch.tensor([1.0, 2, 3]))
    assert scene.points is not None
    assert scene.point_colors is not None
    assert torch.allclose(scene.points, torch.tensor([[0.1, 0.2, 0.3], [1, 2, 3]]))
    assert torch.allclose(scene.point_colors[0], torch.tensor([1.0, 0, 0.2]))
    assert torch.equal(scene.image(0), torch.ones(20, 40, 3))
    assert torch.allclose(scene.camera_centers()[0], torch.tensor([0.0, 0, -4]))
    assert scene.extent() > 0
    assert scene.subset([1]).names == ["b.png"]


@pytest.mark.parametrize("place", ["sparse/cameras.bin", "sparse/0/cameras.txt", "sparse/1/cameras.bin"])
def test_cameras_in_another_place_are_named_not_computed_again(tmp_path: Path, place: str) -> None:
    _write_colmap(tmp_path)
    (tmp_path / place).parent.mkdir(exist_ok=True)
    (tmp_path / "sparse/0/cameras.bin").rename(tmp_path / place)
    with pytest.raises(ValueError, match=rf"{place}: cameras are read from .*sparse/0/cameras.bin only"):
        load_scene(tmp_path)


def test_a_scene_far_from_the_origin_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _write_colmap(tmp_path)
    load_colmap(tmp_path)
    assert "32-bit" not in caplog.text
    turned = colmap.read_images
    monkeypatch.setattr(colmap, "read_images", lambda path: [(n, c, q, t + 5.4e6) for n, c, q, t in turned(path)])
    load_colmap(tmp_path)
    assert "32-bit numbers are too coarse" in caplog.text


def test_each_image_folder_gets_cameras_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for folder in ("images", "images_4"):
        (tmp_path / folder).mkdir()
        Image.new("RGB", (8, 6)).save(tmp_path / folder / "a.png")
    made = []
    monkeypatch.setattr(opening, "_place", lambda folder, to: made.append((folder.name, to.name)))
    monkeypatch.setattr(opening, "load_colmap", lambda *_, **__: None)
    load_scene(tmp_path)
    load_scene(tmp_path, images="images_4")
    assert made == [("images", "undistorted"), ("images_4", "undistorted_images_4")]


def test_sixteen_bits_of_grey_are_scaled(tmp_path: Path) -> None:
    ramp = np.linspace(0, 65535, 64, dtype=np.uint16).reshape(8, 8)
    Image.fromarray(ramp).save(tmp_path / "a.png")
    with Image.open(tmp_path / "a.png") as image:
        grey = np.asarray(_eight_bits(image).convert("RGB"))
    assert np.abs(grey[..., 0] / 255 - ramp / 65535).max() < 0.005


def test_a_lens_is_refused_with_the_way_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(colmap, "LENSES", False)
    _write_colmap(tmp_path / "pinhole")  # a radial camera with nothing in it is a pinhole
    assert load_colmap(tmp_path / "pinhole").Ks[1, 0, 0] == 12.5
    _write_colmap(tmp_path / "lens", distortion=0.1)
    with pytest.raises(ValueError, match="camelsplat poses --undistort"):
        load_colmap(tmp_path / "lens")
    (tmp_path / "lens" / "undistorted").mkdir()
    with pytest.raises(ValueError, match=r"undistorted looks like the result of that"):
        load_colmap(tmp_path / "lens")


def _photos(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.new("RGB", (40, 20)).save(folder / name)


def test_a_folder_without_a_scene_says_what_is_there(tmp_path: Path) -> None:
    _photos(tmp_path / "photos", "a.png", "b.png")
    for name in ("empty", "text"):
        (tmp_path / name).mkdir()
    (tmp_path / "text" / "notes.txt").write_text("x")
    cases = {
        "photoz": "there is no folder .*photoz",
        "empty": "the folder .*empty is empty",
        "text": r"text holds no photos \(.jpg, .png\) and no COLMAP scene",
        "text/notes.txt": "notes.txt is a file, not a folder",
    }
    for name, message in cases.items():
        with pytest.raises(FileNotFoundError, match=message):
            load_scene(tmp_path / name)
        with pytest.raises(SystemExit, match=message):  # one line, from every command
            cli.main(["train", str(tmp_path / name), "--device", "cpu", "--out", str(tmp_path / "out")])
        with pytest.raises(SystemExit, match=message):
            cli.main(["poses", str(tmp_path / name)])


@pytest.mark.parametrize(("missing", "warned"), [(1, False), (2, True)])
def test_many_photos_without_a_place_come_with_advice(
    missing: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, *, warned: bool
) -> None:
    def reconstruct(_folder: Path, _sparse: Path, *, undistorted: Path, max_size: int) -> Reconstruction:  # noqa: ARG001
        _write_colmap(undistorted)
        return Reconstruction(["a.png", "b.png"], names[2:], 2, 0.5)

    names = ["a.png", "b.png", "c.png", "d.png"][: 2 + missing]
    monkeypatch.setattr(opening, "reconstruct", reconstruct)
    _photos(tmp_path, *names)
    load_scene(tmp_path)
    assert ("sharp photos of something with texture" in caplog.text) == warned


def test_photos_are_placed_once_and_changes_are_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    placed: list[Path] = []

    def reconstruct(folder: Path, sparse: Path, *, undistorted: Path, max_size: int) -> Reconstruction:
        assert (sparse, max_size) == (tmp_path / "colmap/0", 1600)
        placed.append(folder)
        _write_colmap(undistorted)
        return Reconstruction(["a.png", "b.png"], [], 2, 0.5)

    monkeypatch.setattr(opening, "reconstruct", reconstruct)
    caplog.set_level(logging.INFO, "camelsplat")
    _photos(tmp_path, "a.png", "b.png")
    assert load_scene(tmp_path).names == ["a.png", "b.png"]
    with pytest.raises(FileNotFoundError, match=r"there is no folder .*nonsense"):
        load_scene(tmp_path, images="nonsense")
    caplog.clear()
    assert len(load_scene(tmp_path)) == 2
    assert caplog.messages == [f"using the cameras of 2 photos in {tmp_path / 'undistorted'}"]
    _photos(tmp_path, *(f"new{i}.png" for i in range(6)))
    (tmp_path / "a.png").unlink()
    assert len(load_scene(tmp_path)) == 2  # nothing is done again unasked
    assert caplog.messages[-3:] == [
        "photos without a camera, not used: 6 (new0.png, new1.png, new2.png, new3.png, new4.png, ...)",
        "photos gone, but still used: 1 (a.png)",
        f"if photos came or went since: delete {tmp_path / 'undistorted'} to place all of them again",
    ]
    for path in tmp_path.glob("*.png"):
        path.unlink()
    assert len(load_scene(tmp_path)) == 2  # the placed photos are enough
    assert placed == [tmp_path]


def test_cameras_beside_the_photos(tmp_path: Path) -> None:
    """What `camelsplat poses` makes of a folder of photos."""
    _write_colmap(tmp_path)
    for path in (tmp_path / "images").iterdir():
        shutil.move(path, tmp_path)
    (tmp_path / "images").rmdir()
    assert load_scene(tmp_path).names == ["a.png", "b.png"]


def test_the_undistorted_scene_of_poses_is_the_one_to_train_on(tmp_path: Path) -> None:
    _write_colmap(tmp_path)
    _write_colmap(tmp_path / "undistorted")
    assert load_scene(tmp_path).image_paths[0].parent == tmp_path / "undistorted" / "images"
    (tmp_path / "images").rename(tmp_path / "images_4")
    assert load_scene(tmp_path, images="images_4").image_paths[0].parent == tmp_path / "images_4"  # asked for by name


def test_photos_that_changed_after_poses(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write_colmap(tmp_path)
    _write_colmap(tmp_path / "undistorted")
    _photos(tmp_path / "undistorted" / "images", "old.png")  # COLMAP leaves the photos of an earlier run there
    caplog.set_level(logging.WARNING, "camelsplat")
    assert load_scene(tmp_path).names == ["a.png", "b.png"]
    assert not caplog.messages
    _photos(tmp_path / "images", "new.png")
    load_scene(tmp_path)
    again = f"`camelsplat poses {tmp_path} --undistort` places all of them again"
    assert caplog.messages[0] == "photos without a camera, not used: 1 (new.png)"
    assert caplog.messages[1:] == [f"if photos came or went since: {again}, and replaces {tmp_path / 'sparse/0'}"]


def test_an_undistorted_scene_of_another_run_is_left_alone(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """`camelsplat poses` again, without `--undistort`: the cameras that count are the new ones."""
    _write_colmap(tmp_path)
    _write_colmap(tmp_path / "undistorted")
    model = tmp_path / "sparse/0/images.bin"
    model.write_bytes(model.read_bytes().replace(struct.pack("<d", 4.0), struct.pack("<d", 4.5)))
    assert load_scene(tmp_path).image_paths[0].parent == tmp_path / "images"
    assert "undistorted is of another run of COLMAP" in caplog.text


def test_a_folder_is_not_a_scene_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"is a folder; give a file in it, such as gaussians.ply"):
        load(tmp_path)


@pytest.mark.parametrize("name", ["b.png", "b.jpg"])
def test_half_a_photo_is_named(name: str, tmp_path: Path) -> None:
    _write_colmap(tmp_path)
    photo = tmp_path / "images" / name
    (tmp_path / "images" / "b.png").unlink()
    Image.effect_noise((40, 20), 50).save(photo)
    photo.write_bytes(photo.read_bytes()[: photo.stat().st_size // 2])
    scene = load_scene(tmp_path)  # looks at the sizes only
    with pytest.raises(ValueError, match=f"{name} is damaged or incomplete"):
        scene.preload()
    with pytest.raises(ValueError, match=f"damaged or incomplete, replace or remove them: {name}"):
        _look(tmp_path / "images", ["a.png", name])


def test_a_transparent_photo_is_refused(tmp_path: Path) -> None:
    _write_colmap(tmp_path)
    photo, message = tmp_path / "images" / "a.png", r"a\.png is transparent in places, and masks are not supported yet"
    Image.new("RGBA", (40, 20), (9, 9, 9, 255)).save(photo)  # as screenshots are: the channel is there, all opaque
    assert load_scene(tmp_path).raw(0)[0, 0].tolist() == [9, 9, 9]
    assert _look(tmp_path / "images", ["a.png"]) == ({(40, 20)}, {"a.png": 0})
    for transparent in (Image.new("RGBA", (40, 20), (9, 9, 9, 254)), Image.new("LA", (40, 20), (9, 0))):
        transparent.save(photo)
        with pytest.raises(ValueError, match=message):
            load_scene(tmp_path).preload()
        with pytest.raises(ValueError, match=message):  # before COLMAP places the photos
            _look(tmp_path / "images", ["a.png"])


def test_a_folder_of_masks_is_named(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write_colmap(tmp_path)
    (tmp_path / "masks").mkdir()
    load_scene(tmp_path)
    assert caplog.messages == [f"{tmp_path / 'masks'} is not used: masks are not supported yet"]


def test_split_every_nth() -> None:
    train, test = split_every_nth(20, 8)
    assert test == [0, 8, 16]
    assert len(train) == 17
    assert not set(train) & set(test)


def test_ply_round_trip(tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(0)
    gaussians = from_points(torch.rand(7, 3, generator=g), torch.rand(7, 3, generator=g), sh_degree=2)
    gaussians.params["shN"].data = torch.rand(7, 8, 3, generator=g)
    gaussians.params["quats"].data = torch.rand(7, 4, generator=g)
    save_ply(gaussians, tmp_path / "g.ply")
    loaded = load_ply(tmp_path / "g.ply")
    for name, value in gaussians.params.items():
        assert torch.equal(loaded.params[name], value), name
    header = (tmp_path / "g.ply").read_bytes().split(b"end_header\n")[0].decode()
    assert "property float f_rest_23" in header
    assert "element vertex 7" in header
    # f_rest is channel-major: f_rest_1 is the red coefficient of the second higher-order basis function.
    table = np.frombuffer((tmp_path / "g.ply").read_bytes().split(b"end_header\n", 1)[1], "<f4").reshape(7, -1)
    assert table[0, 9 + 1] == gaussians.params["shN"][0, 1, 0]
    assert table[0, 9 + 8] == gaussians.params["shN"][0, 0, 1]


def test_ply_with_more_than_vertices(tmp_path: Path) -> None:
    """Some programs append the camera to the Gaussians: it is not a property of them."""
    gaussians = from_points(torch.rand(7, 3), torch.rand(7, 3), sh_degree=1)
    save_ply(gaussians, tmp_path / "g.ply")
    header, body = (tmp_path / "g.ply").read_bytes().split(b"end_header\n", 1)
    header += b"element extrinsic 16\nproperty float extrinsic\nelement image_size 2\nproperty uint image_size\n"
    body += np.eye(4, dtype="<f4").tobytes() + np.array([64, 48], "<u4").tobytes()
    (tmp_path / "camera.ply").write_bytes(header + b"end_header\n" + body)
    loaded = load_ply(tmp_path / "camera.ply")
    for name, value in gaussians.params.items():
        assert torch.equal(loaded.params[name], value), name


@pytest.mark.parametrize("suffix", [".ply", ".spz", ".sog", ".PLY"])
def test_the_suffix_chooses_the_format(suffix: str, tmp_path: Path) -> None:
    scene, g = synthetic_scene(n_gaussians=30, size=16)
    save(g, tmp_path / f"g{suffix}")
    loaded = load(tmp_path / f"g{suffix}", device="cpu")
    assert len(loaded) == 30
    assert torch.allclose(render(loaded, scene[0]).image, render(g, scene[0]).image, atol=0.02)
    with pytest.raises(ValueError, match=r"unknown format '.obj'; known: .ply .sog .spz"):
        save(g, tmp_path / "g.obj")
    with pytest.raises(ValueError, match="unknown format"):
        load(tmp_path / "g.splat")


def test_a_loaded_set_lies_in_memory_as_the_kernels_read_it(tmp_path: Path) -> None:
    """They get an address and no strides; a .ply holds the coefficients by channel, the set by coefficient."""
    save(from_points(torch.rand(7, 3), torch.rand(7, 3), sh_degree=3, device="cpu"), tmp_path / "g.ply")
    for loaded in (load(tmp_path / "g.ply", device="cpu"), load_ply(tmp_path / "g.ply").copy()):
        assert all(value.is_contiguous() for value in loaded.params.raw.values())


def test_rows_that_are_no_numbers_are_left_out(tmp_path: Path) -> None:
    """One of them would make a whole .sog useless, and the first camera of the viewer too."""
    g = from_points(torch.rand(9, 3), torch.rand(9, 3), device="cpu")
    with torch.no_grad():
        g.params.raw["means"][2, 0] = float("nan")
        g.params.raw["scales"][5, 1] = -float("inf")  # a length of zero is one
    save_ply(g, tmp_path / "g.ply")
    with pytest.warns(UserWarning, match=r"g.ply: 1 Gaussians have values that are no numbers"):
        loaded = load(tmp_path / "g.ply", device="cpu")
    assert len(loaded) == 8
    assert loaded.params["scales"][4, 1] == -20
    save(loaded, tmp_path / "g.sog")
    assert all(value.isfinite().all() for value in load(tmp_path / "g.sog", device="cpu").params.values())


@pytest.mark.parametrize("suffix", [".ply", ".spz", ".sog"])
def test_half_a_file_is_named(suffix: str, tmp_path: Path) -> None:
    path = tmp_path / f"scene{suffix}"
    save(from_points(torch.rand(500, 3), torch.rand(500, 3), device="cpu"), path)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.raises(ValueError, match=rf"scene\{suffix} is damaged or incomplete \(.+\)"):
        load(path, device="cpu")
    with pytest.raises(SystemExit, match=rf"scene\{suffix} is damaged"):
        cli.main(["convert", str(path), str(tmp_path / "x.ply")])
    with pytest.raises(SystemExit, match=r"No such file or directory: .*nowhere"):
        cli.main(["convert", str(tmp_path / f"nowhere{suffix}"), str(tmp_path / "x.ply")])


def test_a_file_holds_plain_gaussians(tmp_path: Path) -> None:
    """The Mip filter goes into the scales of the file, own attributes are lost with a word; the set stays as it is."""
    scene, g = synthetic_scene(n_gaussians=30, size=16)
    g.buffers["filter3d"] = torch.full((30,), 0.05)
    g.add("feature", torch.zeros(30, 4), lr=1e-3)
    before = g.get("scales").detach().clone()
    with pytest.warns(UserWarning, match="does not hold your own attributes: feature"):
        save(g, tmp_path / "g.ply")
    assert torch.equal(g.get("scales"), before)
    assert "filter3d" in g.buffers
    loaded = load(tmp_path / "g.ply", device="cpu")
    assert bool((loaded.get("scales") > before).all())
    assert torch.allclose(render(loaded, scene[0]).image, render(g, scene[0]).image, atol=1e-5)


def test_save_an_image(tmp_path: Path) -> None:
    image = torch.linspace(-0.1, 1.1, 48).reshape(4, 4, 3)
    save(image, tmp_path / "a.png")
    with Image.open(tmp_path / "a.png") as stored:
        assert np.array_equal(np.asarray(stored), (image.clamp(0, 1) * 255).round().numpy())
    with pytest.raises(ValueError, match="unknown format"):
        save(image, tmp_path / "a.ply")

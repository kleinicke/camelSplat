"""Posed-image scenes: their views, reading images smaller."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from PIL import Image

from camelsplat.data.scene import Scene
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.data.view import View

if TYPE_CHECKING:
    from pathlib import Path


def _scene(tmp_path: Path) -> Scene:
    rgb = np.zeros((60, 81, 3), dtype=np.uint8)
    rgb[:, 40:] = 255
    Image.fromarray(rgb).save(tmp_path / "0.png")
    K = torch.tensor([[[100.0, 0, 40.5], [0, 100.0, 30.0], [0, 0, 1]]])
    return Scene(
        names=["0.png"], viewmats=torch.eye(4)[None], Ks=K, sizes=[(81, 60)],
        image_paths=[tmp_path / "0.png"],
    )  # fmt: skip


def test_downscaled(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    assert scene.downscaled(1) is scene
    scene.raw(0)  # an image that has been read does not keep the scene from being shrunk
    small = scene.downscaled(2)
    assert small.sizes == [(40, 30)]
    assert small.raw(0).shape == (30, 40, 3)
    # the intrinsics follow the actual size ratio: the image edges stay at the edges
    assert torch.allclose(small.Ks[0, 0], torch.tensor([100.0 * 40 / 81, 0, 40.5 * 40 / 81]))
    assert torch.allclose(small.Ks[0, 1], torch.tensor([0, 50.0, 15.0]))
    assert scene.raw(0).shape == (60, 81, 3)  # the original is unchanged


def test_downscaled_needs_files(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    in_memory = replace(scene, images=[scene.raw(0)], image_paths=[])
    with pytest.raises(ValueError, match="images read from files"):
        in_memory.downscaled(2)


def test_preload_decodes_every_image(tmp_path: Path) -> None:
    paths = []
    for i in range(3):
        paths.append(tmp_path / f"{i}.png")
        Image.fromarray(np.full((4, 5, 3), 40 * i, dtype=np.uint8)).save(paths[-1])
    scene = Scene(
        names=[p.name for p in paths],
        viewmats=torch.eye(4).repeat(3, 1, 1),
        Ks=torch.eye(3).repeat(3, 1, 1),
        sizes=[(5, 4)] * 3,
        image_paths=paths,
    )
    scene.preload(workers=2)
    assert [int(im[0, 0, 0]) for im in scene.images] == [0, 40, 80]


def test_a_scene_is_a_list_of_views() -> None:
    scene, _ = synthetic_scene(n_views=9, size=16)
    views = list(scene)
    assert [view.name for view in views] == scene.names
    assert views[3].image is not None
    assert torch.equal(views[3].image, scene.image(3))
    assert torch.allclose(views[3].center, scene.camera_centers()[3], atol=1e-6)
    assert scene.view(3).image is None  # the camera alone, nothing is read
    assert scene[-1].name == scene.names[-1]
    with pytest.raises(IndexError):
        scene[9]
    train, test = scene.split()
    assert [view.name for view in test] == ["000.png", "008.png"]  # a photo keeps its name in every part
    assert len(train) == 7
    with pytest.raises(ValueError, match="there is no view 9: the scene has 9, numbered from 0"):
        scene.subset([1, 9])


def test_a_view_is_one_camera() -> None:
    with pytest.raises(ValueError, match=r"one camera.*got \[1, 4, 4\] and \[3, 3\]"):
        View(torch.eye(4)[None], torch.eye(3), 8, 8)


def test_look_at_and_moved() -> None:
    view = View.look_at((3.0, 0, 1), (0, 0, 1), (0, 0, 1), fov_y=60, width=40, height=20)
    assert torch.allclose(view.center, torch.tensor([3.0, 0, 1]), atol=1e-6)
    edge = view.K @ view.viewmat[:3, :3] @ torch.tensor([-1.0, 0, math.tan(math.radians(30))])  # 30 degrees up
    assert torch.allclose(edge[:2] / edge[2], torch.tensor([20.0, 0.0]), atol=1e-5)  # the middle of the top edge
    xi = torch.tensor([0.1, 0, 0, 0, 0, 0], requires_grad=True)
    moved = view.moved(xi)
    assert float((moved.center - view.center).norm().detach()) == pytest.approx(0.1, abs=1e-6)
    moved.center.sum().backward()
    assert xi.grad is not None
    assert bool(xi.grad.any())
    assert torch.equal(view.moved(torch.zeros(6)).viewmat, view.viewmat)

# SPDX-License-Identifier: Apache-2.0
"""`camelsplat.view`: the camera of the browser, the frames, and the missing optional dependency."""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from camelsplat import cli
from camelsplat import view as viewer
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.data.view import look_at
from camelsplat.io import load
from camelsplat.io.ply import save_ply
from camelsplat.render import render
from camelsplat.scene.gaussians import Gaussians, from_points

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor


def test_the_browser_camera_becomes_a_view_matrix_and_intrinsics() -> None:
    viewmat, K, width, height = viewer.camera_matrices((1.0, 0.0, 0.0, 0.0), (0.5, -1.0, 2.0), math.pi / 2, 1.5, 200)
    assert (width, height) == (300, 200)
    assert torch.allclose(viewmat[:3, :3], torch.eye(3))
    assert torch.allclose(viewmat[:3, 3], torch.tensor([-0.5, 1.0, -2.0]))  # the centre maps to the origin
    assert K[0, 0] == pytest.approx(100.0)  # half the height over tan(45 degrees)
    assert K[1, 1] == pytest.approx(100.0)
    assert (float(K[0, 2]), float(K[1, 2])) == (150.0, 100.0)
    # a quarter turn about the y axis: the camera's +z points along the world's +x
    turned, _, _, _ = viewer.camera_matrices((math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0), (0.0, 0.0, 0.0), 1.0, 1.0, 8)
    ahead = turned[:3, :3] @ torch.tensor([1.0, 0.0, 0.0])
    assert torch.allclose(ahead, torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)


def test_a_frame_is_the_render_of_the_scene() -> None:
    scene, gaussians = synthetic_scene(n_gaussians=40, n_views=2, size=24)
    width, height = scene.sizes[0]
    view = viewer.SceneView(gaussians)
    assert view.backend == "reference"  # a CPU scene
    frame = view.frame(scene.viewmats[0], scene.Ks[0], width, height)
    assert frame.shape == (height, width, 3)
    assert frame.dtype == np.uint8
    with torch.no_grad():
        out = render(gaussians, scene.view(0))
    expected = (out.image.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    assert np.array_equal(frame, expected)
    alpha = view.frame(scene.viewmats[0], scene.Ks[0], width, height, mode="alpha")
    depth = view.frame(scene.viewmats[0], scene.Ks[0], width, height, mode="depth")
    assert alpha.max() > 0
    assert depth.max() > 0
    assert not depth[alpha[..., 0] == 0].any()  # and nothing is drawn where there is no scene


def test_the_page_is_for_this_machine_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = []

    def server(*, host: str, port: int, verbose: bool) -> MagicMock:
        asked.append((host, port, verbose))
        return MagicMock(get_port=lambda: port + 1)  # viser takes the next one if a port is taken

    monkeypatch.setitem(sys.modules, "viser", SimpleNamespace(ViserServer=server))
    monkeypatch.setattr(viewer, "wait", lambda _: None)
    _, gaussians = synthetic_scene(n_gaussians=10, n_views=2, size=16)
    save_ply(gaussians, tmp_path / "scene.ply")
    command = ["view", str(tmp_path / "scene.ply"), "--device", "cpu"]
    cli.main(command)
    cli.main([*command, "--host", "0.0.0.0", "--port", "9000"])  # noqa: S104 - what the option is for
    assert asked == [("127.0.0.1", 8080, False), ("0.0.0.0", 9000, False)]  # noqa: S104
    said = capsys.readouterr().out
    assert "http://localhost:8081 " in said
    assert "http://0.0.0.0:9001 " in said


def test_pictures_that_a_newer_camera_has_overtaken_are_not_drawn() -> None:
    drawn, waiting = [], []

    def draw(client: SimpleNamespace) -> None:
        drawn.append(client.camera)
        if client.camera == 0:  # meanwhile the mouse moves on; viser calls from a thread per event
            for moved in range(1, 9):
                client.camera = moved
                waiting.append(threading.Thread(target=call, args=(client,)))
                waiting[-1].start()
            time.sleep(0.1)

    call = viewer.newest_only(draw)
    call(SimpleNamespace(client_id=7, camera=0))
    for thread in waiting:
        thread.join()
    assert drawn == [0, 8]


def test_view_names_the_extra_when_viser_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, gaussians = synthetic_scene(n_gaussians=10, n_views=2, size=16)
    save_ply(gaussians, tmp_path / "scene.ply")
    assert len(load(tmp_path / "scene.ply", device="cpu")) == len(gaussians)
    monkeypatch.setitem(sys.modules, "viser", None)  # importing it now fails
    with pytest.raises(SystemExit, match=r"camelsplat\[view\]"):
        cli.main(["view", str(tmp_path / "scene.ply"), "--device", "cpu"])


def _room() -> Gaussians:
    """Gaussians on the walls, the floor and the ceiling of a room of 6 x 3 x 4, most of them on the wall at +x."""
    rng = torch.Generator().manual_seed(0)
    size = torch.tensor([6.0, 3.0, 4.0])
    walls = []
    for axis, side, count in ((0, 0, 400), (0, 1, 2000), (1, 0, 400), (1, 1, 400), (2, 0, 400), (2, 1, 400)):
        points = torch.rand(count, 3, generator=rng)
        points[:, axis] = float(side)
        walls.append((points - 0.5) * size)
    walls.append(torch.full((20, 3), 500.0))  # floaters
    points = torch.cat(walls)
    return from_points(points, torch.full_like(points, 0.5), opacity=0.9, device="cpu")


def _cameras(centers: Tensor, targets: Tensor) -> Tensor:
    up = torch.tensor([0.0, -1.0, 0.0])
    return torch.stack([look_at(c, t, up) for c, t in zip(centers, targets, strict=True)])


def test_without_cameras_a_room_is_looked_at_from_inside() -> None:
    position, target = viewer.first_pose(_room())
    assert (position.abs() < torch.tensor([2.0, 1.0, 1.0])).all()  # a metre from every wall
    assert target[0] - position[0] > 0.9 * (target - position).norm()  # towards the wall with most to see
    assert 1.0 < float((target - position).norm()) < 2.0  # and a drag turns about a point before it


def test_a_drag_goes_around_an_object_but_stays_near_in_a_room() -> None:
    turn = torch.linspace(0, 2 * math.pi, 41)[:-1]
    ring = 3 * torch.stack([turn.sin(), torch.zeros(40), turn.cos()], dim=-1)
    centre = torch.tensor([0.0, 1.0, 0.0]).expand(40, 3)
    assert viewer.turning_radius(_cameras(ring, centre)) == pytest.approx(6.0, rel=0.05)
    assert viewer.turning_radius(_cameras(ring, 2 * ring)) == pytest.approx(0.75, rel=0.05)  # with their backs to it


def test_the_page_starts_at_a_photo_and_turns_about_what_is_near(tmp_path: Path) -> None:
    turn = torch.linspace(0, 2 * math.pi, 41)[:-1]
    ring = torch.stack([turn.sin(), torch.zeros(40), turn.cos()], dim=-1)
    viewmats = _cameras(ring, 2 * ring)
    scene = replace(synthetic_scene(n_gaussians=4, n_views=40, size=8)[0], viewmats=viewmats)
    scene.save_cameras(tmp_path / "cameras.json")
    server, shown = MagicMock(), viewer.SceneView(_room())
    stands = viewer.Stands(server, shown, tmp_path / "scene.ply")
    assert np.allclose(server.initial_camera.up, (0, -1, 0), atol=0.02)
    assert np.allclose(server.initial_camera.position, ring[0], atol=1e-5)
    assert np.allclose(server.initial_camera.look_at, 1.25 * ring[0], atol=1e-5)  # a quarter of the cameras' distance
    assert server.gui.add_slider.call_args.kwargs["max"] == 40
    client = SimpleNamespace(camera=SimpleNamespace(fov=1.0, aspect=1.0))
    stands.go(client, 10)  # looks along +x; the wall is 2 away, and `reach` is nearer
    assert np.allclose(client.camera.position, ring[10], atol=1e-5)
    half = math.sqrt(0.5)
    client.camera.wxyz = (half, 0.0, half, 0.0)
    client.camera.look_at = np.array([50.0, 0.0, 0.0])
    stands.aim(client)
    assert np.allclose(client.camera.look_at, 1.25 * ring[10], atol=1e-3)
    stands.reach = 6.0
    stands.aim(client)
    assert np.allclose(client.camera.look_at, (3.0, 0.0, 0.0), atol=0.1)  # now the wall itself


def test_cameras_that_do_not_agree_on_up_show_the_first_photo_as_it_is(tmp_path: Path) -> None:
    same = _cameras(torch.rand(5, 3), torch.rand(5, 3) + torch.tensor([0.0, 0.0, 1000.0]))
    assert torch.allclose(viewer.up_direction(same), torch.tensor([0.0, -1.0, 0.0]), atol=0.01)
    turned = same.clone()
    turned[:, :2] = torch.stack([same[:, 1], -same[:, 0]], dim=1)  # on its side; the world is upright all the same
    assert torch.allclose(viewer.up_direction(turned), torch.tensor([0.0, -1.0, 0.0]), atol=0.01)
    assert len(viewer.training_cameras(tmp_path / "scene.ply")) == 0
    (tmp_path / "cameras.json").write_text('[{"id": 0, "position": [0, 0, 0]}]')  # as another program writes it
    assert len(viewer.training_cameras(tmp_path / "scene.ply")) == 0

# SPDX-License-Identifier: Apache-2.0
"""An interactive view of a trained scene in the browser: `camelsplat view scene.ply`.

The page is served by viser (Apache-2.0, an optional dependency: the `view` extra); every frame is rendered by
camelSplat's own renderer, so a scene looks here as it did to the training loss. Open the address
the command prints, on the machine itself or through a forwarded port.

    from camelsplat.view import view
    view("out/garden/gaussians.ply")          # blocks until interrupted
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch

from camelsplat import _kernels
from camelsplat.data._colmap_worker import upright
from camelsplat.data.view import View
from camelsplat.io import load
from camelsplat.ops.reference import quat_to_rotmat
from camelsplat.render import render

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from torch import Tensor

    from camelsplat.scene.gaussians import Gaussians

log = logging.getLogger(__name__)
Mode = Literal["colour", "depth", "alpha"]
MODES: tuple[Mode, ...] = ("colour", "depth", "alpha")


def camera_matrices(
    wxyz: Any,  # noqa: ANN401 - four numbers, whatever holds them
    position: Any,  # noqa: ANN401 - three numbers
    fov: float,
    aspect: float,
    height: int,
) -> tuple[Tensor, Tensor, int, int]:
    """World-to-camera matrix and intrinsics of a browser camera.

    Args:
        wxyz: Rotation of the camera in the world, as a quaternion `(w, x, y, z)`; the camera looks along its +z
            with +y down (the OpenCV convention, which viser uses too).
        position: The camera's centre in the world.
        fov: Vertical field of view in radians.
        aspect: Width over height of the browser's canvas.
        height: Height of the image to render, in pixels.

    Returns:
        `(viewmat [4, 4], K [3, 3], width, height)`.
    """
    width = max(1, round(height * aspect))
    rotation = quat_to_rotmat(torch.as_tensor(wxyz, dtype=torch.float32).reshape(1, 4))[0]
    center = torch.as_tensor(position, dtype=torch.float32).reshape(3)
    viewmat = torch.eye(4)
    viewmat[:3, :3] = rotation.T
    viewmat[:3, 3] = -rotation.T @ center
    focal = 0.5 * height / math.tan(0.5 * fov)
    K = torch.tensor([[focal, 0.0, 0.5 * width], [0.0, focal, 0.5 * height], [0.0, 0.0, 1.0]])
    return viewmat, K, width, height


class SceneView:
    """A trained scene and the frames a viewer asks for.

    Attributes:
        gaussians: The scene.
        backend: The render tier (`"auto"`: the kernels on a CUDA device, the reference tier elsewhere).
    """

    def __init__(self, gaussians: Gaussians, *, backend: str = "auto") -> None:
        """Wrap a scene; it is rendered on the device it is on."""
        self.gaussians = gaussians
        on_gpu = gaussians.params["means"].device.type == "cuda"
        self.backend = backend if backend != "auto" else "cuda" if on_gpu else "reference"
        self._lock = threading.Lock()  # one frame at a time: the browser asks from several threads

    @torch.no_grad()
    def frame(
        self,
        viewmat: Tensor,
        K: Tensor,
        width: int,
        height: int,
        *,
        mode: Mode = "colour",
        sh_degree: int | None = None,
    ) -> np.ndarray:
        """One image `[height, width, 3]`, uint8.

        Args:
            viewmat: World-to-camera matrix `[4, 4]`.
            K: Intrinsics `[3, 3]`.
            width: Image width in pixels.
            height: Image height in pixels.
            mode: `"colour"`, `"depth"` (near is bright, scaled to the frame's own range) or `"alpha"`.
            sh_degree: Highest spherical-harmonics degree used for the colour (default: all the scene has).
        """
        with self._lock:
            out = render(
                self.gaussians,
                View(viewmat, K, width, height),
                sh_degree=sh_degree,
                backend=self.backend,
                depth=mode == "depth",
            )
        alpha = out.alpha.reshape(height, width, 1)
        if mode == "colour":
            image = out.image.reshape(height, width, 3)
        elif mode == "alpha":
            image = alpha.expand(-1, -1, 3)
        else:
            if out.depth is None:
                msg = "this render has no depth"
                raise ValueError(msg)
            depth = out.depth.reshape(height, width, 1) / alpha.clamp_min(1e-6)
            solid = alpha > 0.5  # noqa: PLR2004 - where there is a surface to speak of
            near = depth[solid].min() if solid.any() else depth.new_tensor(0.0)
            far = depth[solid].max() if solid.any() else depth.new_tensor(1.0)
            closeness = 1 - ((depth - near) / (far - near).clamp_min(1e-6)).clamp(0, 1)
            image = (alpha * closeness).expand(-1, -1, 3)
        return (image.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()

    @torch.no_grad()
    def distance(self, viewmat: Tensor, K: Tensor, width: int, height: int) -> float:
        """How far away the scene is in the middle of a picture; infinitely far if there is nothing solid."""
        with self._lock:
            out = render(self.gaussians, View(viewmat, K, width, height), backend=self.backend, depth=True)
        if out.depth is None:
            msg = "this render has no depth"
            raise ValueError(msg)
        middle = (slice(height // 3, height - height // 3), slice(width // 3, width - width // 3))
        alpha, depth = out.alpha.reshape(height, width)[middle], out.depth.reshape(height, width)[middle]
        solid = alpha > 0.5  # noqa: PLR2004
        return float((depth[solid] / alpha[solid]).median()) if solid.any() else math.inf


def training_cameras(path: Path | str) -> Tensor:
    """World-to-camera matrices `[V, 4, 4]` of the `cameras.json` beside a scene file, as `train` writes it; or none."""
    try:
        cameras = json.loads(Path(path).with_name("cameras.json").read_text())
        return torch.tensor([camera["world_to_camera"] for camera in cameras]).reshape(-1, 4, 4)
    except (OSError, ValueError, KeyError, TypeError):  # none, or a file of another program by that name
        return torch.empty(0, 4, 4)


def up_direction(viewmats: Tensor) -> Tensor:
    """Which way is up `[3]` for these cameras: what they agree on, or the side of the first photo nearest to -y."""
    up = upright(viewmats[:, :3, :3].double().numpy())
    if up is not None:
        return torch.from_numpy(up).float()
    sides = torch.cat([viewmats[0, :2, :3], -viewmats[0, :2, :3]])
    return sides[sides[:, 1].argmin()]


def turning_radius(viewmats: Tensor) -> float:
    """How far ahead the point may at most be that a drag of the mouse turns the camera about.

    Cameras around an object have the middle of them all in front, and are to go around the object. In a room they look
    everywhere, and a turn about the wall ahead would end outside: there the point is near, as if turning one's head.
    """
    centers = -(viewmats[:, :3, :3].transpose(1, 2) @ viewmats[:, :3, 3:])[..., 0]
    inward = centers.median(dim=0).values - centers
    distance = inward.norm(dim=-1)
    around = (inward * viewmats[:, 2, :3]).sum(-1) > 0.5 * distance  # the middle is within 60 degrees of straight ahead
    spread = float(distance.median()) or 1.0  # one or two photos have none
    return spread * (2.0 if around.float().mean() > 0.9 else 0.25)  # noqa: PLR2004


def first_pose(gaussians: Gaussians) -> tuple[Tensor, Tensor]:
    """Where to start in a scene without cameras: `(position, look_at)`.

    It is the place with the most space around it, of those between the quarter and the three-quarter point of the
    Gaussians along each axis, which is inside also where the scene is a room. The camera looks level, -y being up, to
    where most Gaussians are, and at a point no farther than the space around it.
    """
    means = gaussians.params["means"].detach()
    solid = means[gaussians.get("opacities").detach().reshape(-1) > 0.5]  # noqa: PLR2004
    means = solid if len(solid) else means
    means = means[:: 1 + len(means) // 50_000]
    low, high = means.quantile(means.new_tensor([0.25, 0.75]), dim=0)
    steps = torch.linspace(0, 1, 9).to(means)
    places = low + (high - low) * torch.cartesian_prod(steps, steps, steps)
    space, best = torch.cdist(places, means).min(dim=1).values.max(dim=0)
    angles = torch.arange(16).to(means) * math.pi / 8
    ways = torch.stack([angles.sin(), torch.zeros_like(angles), angles.cos()], dim=-1)
    seen = torch.nn.functional.normalize(means - places[best], dim=-1) @ ways.T > math.cos(math.radians(35))
    return places[best], places[best] + space.clamp_min(1e-3) * ways[seen.sum(dim=0).argmax()]


class Stands:
    """Where the cameras of the browsers stand: at the start, at a photo, and what a drag of the mouse turns them about.

    Attributes:
        poses: `(position, look_at)` of every training photo, or of the one place to start from.
        reach: How far ahead of a camera the point to turn about may be.
    """

    def __init__(self, server: Any, scene: SceneView, path: Path | str) -> None:  # noqa: ANN401 - viser's server
        """Set up the page of `server`, from the cameras beside the scene file `path` or from the scene alone."""
        self.scene = scene
        up, cameras = torch.tensor([0.0, -1.0, 0.0]), training_cameras(path)
        if len(cameras):
            up, self.reach = up_direction(cameras), turning_radius(cameras)
            self.poses = [(c[:3, 3], c[:3, 3] + self.reach * c[:3, 2]) for c in torch.linalg.inv(cameras)]
        else:
            position, look_at = (x.cpu() for x in first_pose(scene.gaussians))
            self.poses, self.reach = [(position, look_at)], float((look_at - position).norm())
        start = server.initial_camera  # also where "Reset View" goes
        start.up, (start.position, start.look_at) = up.numpy(), (x.numpy() for x in self.poses[0])
        server.gui.add_markdown(
            "Drag to look around, scroll to come closer. Keys: W A S D to walk, Q and E down and up."
        )
        if len(self.poses) > 1:
            photo = server.gui.add_slider("photo", min=1, max=len(self.poses), step=1, initial_value=1)
            photo.on_update(lambda event: self.go(event.client, int(photo.value) - 1))
        self._resting: dict[int, threading.Timer] = {}
        server.on_client_connect(lambda client: client.camera.on_update(lambda _: self.moved(client)))

    def go(self, client: Any, i: int) -> None:  # noqa: ANN401 - viser's client
        """Put a browser where photo `i` was taken."""
        if client is not None:  # viser: not a person who moved the slider
            client.camera.position, client.camera.look_at = (x.numpy() for x in self.poses[i])

    def moved(self, client: Any) -> None:  # noqa: ANN401 - viser's client
        """Aim once the camera rests: not in the middle of a drag."""
        if client.client_id in self._resting:
            self._resting[client.client_id].cancel()
        timer = self._resting[client.client_id] = threading.Timer(0.3, self.aim, [client])
        timer.daemon = True
        timer.start()

    def aim(self, client: Any) -> None:  # noqa: ANN401 - viser's client
        """Let the next drag turn the camera about what is in front of it now, but near enough to stay in the scene."""
        camera = client.camera
        viewmat, K, width, height = camera_matrices(camera.wxyz, camera.position, camera.fov, camera.aspect, 48)
        distance = max(min(self.scene.distance(viewmat, K, width, height), self.reach), 0.1 * self.reach)
        now = math.dist(camera.look_at, camera.position)
        if abs(distance - now) > 0.1 * now:
            camera.look_at = camera.position + distance * viewmat[2, :3].numpy()


def newest_only(draw: Callable[[Any], None]) -> Callable[[Any], None]:
    """`draw(client)` one at a time, without the calls that a newer one for the same browser has overtaken."""
    newest: dict[int, object] = {}
    drawing = threading.Lock()

    def call(client: Any) -> None:  # noqa: ANN401 - viser's client
        mine = newest[client.client_id] = object()
        with drawing:
            if newest[client.client_id] is mine:
                draw(client)

    return call


def view(
    path: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    device: str | torch.device | None = None,
    backend: str = "auto",
    height: int = 720,
    block: bool = True,
) -> Any:  # noqa: ANN401 - viser's server, an optional dependency
    """Serve an interactive view of a scene file.

    It starts at the first training photo, if the `cameras.json` that `train` wrote is still beside the file.

    Args:
        path: Scene file, `.ply`, `.spz` or `.sog`.
        host: Address to answer on: this machine only, or `"0.0.0.0"` for everyone who can reach it. There is no
            password.
        port: Port of the page; the next free one if it is taken.
        device: Torch device to render on (default: CUDA if there is one).
        backend: Render tier, as in `camelsplat.render.render`.
        height: Height of the rendered images at the start, in pixels; a control on the page changes it.
        block: Wait until interrupted (Ctrl-C). `False` returns the running server; stop it with `.stop()`.

    Returns:
        The running viser server if `block` is false, else `None`. The page is at `http://localhost:<port>`.

    Raises:
        ModuleNotFoundError: If viser is not installed.
    """
    try:
        viser = importlib.import_module("viser")  # optional dependency
    except ModuleNotFoundError as error:
        msg = 'camelsplat view needs viser: pip install "camelsplat[view]"'
        raise ModuleNotFoundError(msg) from error
    if device is None and not torch.cuda.is_available():
        log.warning("rendering on the CPU, which is slow: %s", _kernels.no_cuda_reason())
    scene = SceneView(load(path, device=device or "auto"), backend=backend)
    if scene.backend != "reference":  # here, not in the thread of the first browser that connects
        _kernels.load_module("splat", scene.gaussians.params["means"].device)
    server = viser.ViserServer(host=host, port=port, verbose=False)
    Stands(server, scene, path)
    mode = server.gui.add_dropdown("show", MODES, initial_value="colour")
    rows = server.gui.add_slider("image height", min=120, max=2160, step=60, initial_value=height)
    degrees = round((1 + scene.gaussians.params["shN"].shape[1]) ** 0.5) - 1
    degree = server.gui.add_slider("SH degree", min=0, max=max(degrees, 1), step=1, initial_value=degrees)
    info = server.gui.add_markdown(f"{len(scene.gaussians):,} Gaussians")

    @newest_only
    def draw(client: Any) -> None:  # noqa: ANN401 - viser's client
        camera = client.camera
        started = time.perf_counter()
        matrices = camera_matrices(camera.wxyz, camera.position, camera.fov, camera.aspect, int(rows.value))
        image = scene.frame(*matrices, mode=mode.value, sh_degree=min(int(degree.value), degrees))
        client.scene.set_background_image(image, format="jpeg", jpeg_quality=85)
        info.content = f"{len(scene.gaussians):,} Gaussians, {(time.perf_counter() - started) * 1e3:.0f} ms per frame"

    @server.on_client_connect
    def _connected(client: Any) -> None:  # noqa: ANN401
        client.camera.on_update(lambda _: draw(client))
        draw(client)

    def redraw(_: Any) -> None:  # noqa: ANN401 - viser's event
        for client in server.get_clients().values():
            draw(client)

    for control in (mode, rows, degree):
        control.on_update(redraw)
    if block:
        wait(server)
        return None
    return server


def wait(server: Any) -> None:  # noqa: ANN401 - viser's server
    """Keep a view running until interrupted (Ctrl-C), then stop it."""
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()

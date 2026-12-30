"""Posed images of one scene, as the trainer and the evaluation protocols see them."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from camelsplat.data.view import View

if TYPE_CHECKING:
    from collections.abc import Iterator


def _eight_bits(image: Image.Image) -> Image.Image:
    """The same picture if it has 16 bits of grey, which PIL would cut off at 255 instead of scaling them."""
    if not image.mode.startswith("I;16"):
        return image
    return Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))


def check_opaque(image: Image.Image, path: Path) -> None:
    """Refuse a photo with transparent parts, instead of training on the colours that are hidden in them.

    Whether they are the empty space around an object or pixels without a picture, the file does not say.
    """
    if image.has_transparency_data and np.asarray(image.convert("RGBA"))[..., 3].min() < 255:  # noqa: PLR2004
        msg = (
            f"the photo {path} is transparent in places, and masks are not supported yet. For an object without its "
            "surroundings put the photos on black, the background in training: `magick mogrify -background black "
            "-alpha remove -alpha off *.png` (ImageMagick) does that, and replaces the files"
        )
        raise ValueError(msg)


@dataclass
class Scene:
    """Cameras, photos and an optional point cloud. `scene[i]` is one `View`, and `for view in scene` goes over them.

    Attributes:
        names: Image names, sorted; the order every split and the fixed training order refer to.
        viewmats: World-to-camera transforms `[V, 4, 4]` (OpenCV convention: +z forward).
        Ks: Pinhole intrinsics `[V, 3, 3]`, for the stored image size.
        sizes: `(width, height)` per view.
        image_paths: Image file per view; empty when `images` holds the pixels.
        images: In-memory images `[H, W, 3]` uint8 or float per view (synthetic scenes, caches).
        points: Point cloud for initialisation `[P, 3]`, if any.
        point_colors: RGB in `[0, 1]` `[P, 3]`.
        downscale: Image files are read shrunk by this integer factor (`sizes` and `Ks` already describe the
            shrunk images); see `downscaled`.
    """

    names: list[str]
    viewmats: Tensor
    Ks: Tensor
    sizes: list[tuple[int, int]]
    image_paths: list[Path] = field(default_factory=list)
    images: list[Tensor] = field(default_factory=list)
    points: Tensor | None = None
    point_colors: Tensor | None = None
    downscale: int = 1

    def __len__(self) -> int:
        """Number of views."""
        return len(self.names)

    def __getitem__(self, i: int) -> View:
        """View `i` with its photo, on the CPU."""
        return self.view(i, self.image(i))

    def __iter__(self) -> Iterator[View]:
        """The views in order."""
        return (self[i] for i in range(len(self)))

    def view(self, i: int, image: Tensor | None = None) -> View:
        """The camera of view `i`, without reading its photo."""
        return View(
            self.viewmats[i],
            self.Ks[i],
            *self.sizes[i],
            image=image,
            name=self.names[i],
        )

    def raw(self, i: int) -> Tensor:
        """Image `i` as stored, `[H, W, 3]` uint8 or float. Decoded files are kept as uint8 after the first read."""
        if not self.images:
            self.images = [torch.empty(0)] * len(self)
        if self.images[i].numel() == 0:
            path = self.image_paths[i]
            with Image.open(path) as im:
                try:
                    rgb = _eight_bits(im).convert("RGB")
                except (OSError, SyntaxError) as e:  # PIL does not say which file
                    msg = f"the photo {path} is damaged or incomplete ({e})"
                    raise ValueError(msg) from e
                check_opaque(im, path)
                if self.downscale > 1:
                    rgb = rgb.resize(self.sizes[i], Image.Resampling.BICUBIC)
                self.images[i] = torch.from_numpy(np.asarray(rgb).copy())
        return self.images[i]

    def preload(self, workers: int | None = None) -> None:
        """Decode every image now, in threads: PIL releases the GIL while it decodes, so they run in parallel."""
        if not self.images:
            self.images = [torch.empty(0)] * len(self)
        with ThreadPoolExecutor(workers or min(8, os.cpu_count() or 1)) as pool:
            list(pool.map(self.raw, range(len(self))))

    def image(self, i: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> Tensor:
        """Image `i` as `[H, W, 3]` in `[0, 1]`."""
        return to_unit(self.raw(i).to(device), dtype)

    def downscaled(self, factor: int) -> Scene:
        """The scene with images read `factor` times smaller; 1 returns `self`.

        Sizes are rounded down; the intrinsics are scaled by the actual ratio of the sizes, so the image edges
        stay where they were. Only scenes whose images come from files can be shrunk: they are read again.
        """
        if factor == 1:
            return self
        if factor < 1 or not self.image_paths:
            msg = f"downscale needs a factor >= 1 and images read from files, got {factor}"
            raise ValueError(msg)
        sizes = [(w // factor, h // factor) for w, h in self.sizes]
        ratios = torch.tensor([[s[0] / w, s[1] / h] for s, (w, h) in zip(sizes, self.sizes, strict=True)])
        Ks = self.Ks.clone()
        Ks[:, 0, :] *= ratios[:, :1]
        Ks[:, 1, :] *= ratios[:, 1:]
        return replace(self, images=[], Ks=Ks, sizes=sizes, downscale=self.downscale * factor)

    def camera_centers(self) -> Tensor:
        """Camera positions in world space `[V, 3]`."""
        R, t = self.viewmats[:, :3, :3], self.viewmats[:, :3, 3]
        return -(R.transpose(1, 2) @ t[..., None]).squeeze(-1)

    def extent(self) -> float:
        """Scene scale: 1.1 x the largest distance of a camera from the cameras' mean position.

        Scales the means' learning rate and the size thresholds of densification, as in gsplat's trainer.
        """
        centers = self.camera_centers()
        return 1.1 * float((centers - centers.mean(dim=0)).norm(dim=-1).max())

    def split(self, every: int = 8) -> tuple[Scene, Scene]:
        """The scene as `(train, test)`: every `every`-th photo in name order is held out for scoring."""
        train, test = split_every_nth(len(self), every)
        return self.subset(train), self.subset(test)

    def save_cameras(self, path: Path | str) -> None:
        """Write the cameras as JSON: `name`, `width`, `height`, `K` and `world_to_camera` of every view."""
        views = zip(self.names, self.sizes, self.Ks.tolist(), self.viewmats.tolist(), strict=True)
        cameras = [{"name": n, "width": w, "height": h, "K": K, "world_to_camera": m} for n, (w, h), K, m in views]
        Path(path).write_text(json.dumps(cameras) + "\n")

    def with_cameras(self, path: Path | str) -> Scene:
        """The scene with the poses that `save_cameras` wrote; views the file does not name keep theirs."""
        poses = {camera["name"]: camera["world_to_camera"] for camera in json.loads(Path(path).read_text())}
        if not poses.keys() & set(self.names):
            msg = f"{path} names no view of this scene"
            raise ValueError(msg)
        rows = [torch.tensor(poses[n]) if n in poses else m for n, m in zip(self.names, self.viewmats, strict=True)]
        return replace(self, viewmats=torch.stack(rows))

    def subset(self, indices: list[int]) -> Scene:
        """The same scene with only the given views (points are kept)."""
        if missing := [i for i in indices if not -len(self) <= i < len(self)]:
            msg = f"there is no view {missing[0]}: the scene has {len(self)}, numbered from 0"
            raise ValueError(msg)
        return replace(
            self,
            names=[self.names[i] for i in indices],
            viewmats=self.viewmats[indices],
            Ks=self.Ks[indices],
            sizes=[self.sizes[i] for i in indices],
            image_paths=[self.image_paths[i] for i in indices] if self.image_paths else [],
            images=[self.images[i] for i in indices] if self.images else [],
        )


def to_unit(image: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """A stored image (uint8 in `[0, 255]`, or float) as `dtype` in `[0, 1]`."""
    return image.to(dtype) / 255.0 if image.dtype == torch.uint8 else image.to(dtype)


def split_every_nth(n_views: int, n: int = 8) -> tuple[list[int], list[int]]:
    """`(train, test)` indices: every `n`-th view (0, n, 2n, ...) of the name-sorted list is a test view.

    The LLFF hold-out convention used by Mip-NeRF 360 and 3DGS.
    """
    test = list(range(0, n_views, n))
    held_out = set(test)
    return [i for i in range(n_views) if i not in held_out], test

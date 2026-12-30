"""Cameras and a sparse point cloud from images alone, by structure from motion with COLMAP.

`reconstruct` runs COLMAP through its Python package (`pycolmap`, BSD-3-Clause, an optional dependency), in a
process of its own: SIFT features, matching, mapping with bundle adjustment. The cameras are accurate to a fraction of
a pixel, which is what training needs.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from camelsplat.data.scene import check_opaque

MATCHING = ("exhaustive", "sequential")
MAPPERS = ("incremental", "global")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
PHOTO_SIZE = 1600  # longer side of the images in a scene made from photos: about 2 megapixels, for memory and time
LENS_PHOTOS = 10  # per camera: enough to find four numbers for the distortion of its lens instead of one
ADVICE = "it needs sharp photos of something with texture, each overlapping the next by more than half"
_WORKER = Path(__file__).with_name("_colmap_worker.py")


@dataclass
class Reconstruction:
    """What `reconstruct` found.

    Attributes:
        registered: Names of the images that have a camera.
        missing: Names of the images that could not be placed.
        points: Number of 3D points.
        reprojection_error: Mean reprojection error in pixels.
    """

    registered: list[str]
    missing: list[str]
    points: int
    reprojection_error: float


def image_names(folder: Path | str) -> list[str]:
    """The image files of a folder, sorted by name."""
    return sorted(p.name for p in Path(folder).iterdir() if p.suffix in IMAGE_SUFFIXES)


def _quarters(image: Image.Image) -> int:
    """How many quarter turns to the right show a photo upright, as the camera has noted in it (EXIF)."""
    try:
        return {6: 1, 3: 2, 8: 3}.get(image.getexif().get(0x0112), 0)
    except Exception:  # noqa: BLE001 - notes that cannot be read are no reason to refuse a photo
        return 0


def _look(folder: Path, names: list[str]) -> tuple[set[tuple[int, int]], dict[str, int]]:
    """The sizes that occur among the photos, and `_quarters` of each of them.

    Refuses files that are cut off: COLMAP itself takes the first half of one without a word.
    """

    def look(name: str) -> tuple[tuple[int, int], int] | None:
        try:
            with Image.open(folder / name) as im:
                found = im.size, _quarters(im)
                im.draft("L", (1, 1))  # as small as JPEG can: only decoding shows that the file is whole
                im.load()
                check_opaque(im, folder / name)  # COLMAP drops transparency when it writes the undistorted photos
        except (OSError, SyntaxError):  # PIL has both for a broken PNG
            return None
        return found

    with ThreadPoolExecutor() as pool:
        seen = dict(zip(names, pool.map(look, names), strict=True))
    if damaged := [name for name in names if seen[name] is None]:
        msg = f"{folder}: these photos are damaged or incomplete, replace or remove them: {', '.join(damaged)}"
        raise ValueError(msg)
    whole = {name: found for name, found in seen.items() if found is not None}
    return {size for size, _ in whole.values()}, {name: quarters for name, (_, quarters) in whole.items()}


def reconstruct(
    folder: Path | str,
    sparse: Path | str,
    *,
    matching: str = "exhaustive",
    mapper: str = "incremental",
    camera_model: str | None = None,
    shared_intrinsics: bool = True,
    undistorted: Path | str | None = None,
    max_size: int | None = None,
    seed: int = 0,
) -> Reconstruction:
    """Reconstruct the images in `folder` and write the COLMAP model to `sparse`.

    The world is turned so that -y is up, as far as the photos tell: every viewer then shows the scene upright.
    If the images fall into several models that do not connect, the one with the most images is kept.

    Args:
        folder: Image folder.
        sparse: Where to write `cameras.bin`, `images.bin` and `points3D.bin`.
        matching: `exhaustive` compares all pairs; `sequential` only neighbours in name order, for video frames.
        mapper: `incremental` adds one image after the other, `global` solves for all cameras at once.
        camera_model: COLMAP camera model; `PINHOLE` for images that are already undistorted. By default `OPENCV`, or
            `SIMPLE_RADIAL` with one number for the distortion if there are fewer than ten photos per camera.
        shared_intrinsics: One camera for all images if they have one size (one capture is usually one camera).
        undistorted: Also write a scene of undistorted images with pinhole cameras here (`images` and `sparse/0`),
            as training wants them.
        max_size: Scale the undistorted images down to this many pixels on the longer side.
        seed: Random seed of the robust estimators.

    Raises:
        ImportError: If pycolmap is not installed.
        ValueError: If there are fewer than two images, one is damaged or transparent in places, an option is unknown,
            or no two images could be connected.
        RuntimeError: If COLMAP fails.
    """
    if matching not in MATCHING or mapper not in MAPPERS:
        msg = f"matching must be one of {MATCHING} and mapper one of {MAPPERS}, got {matching!r} and {mapper!r}"
        raise ValueError(msg)
    folder, sparse = Path(folder), Path(sparse)
    names = image_names(folder)
    if len(names) < 2:  # noqa: PLR2004
        msg = f"{folder}: need at least two images"
        raise ValueError(msg)
    if importlib.util.find_spec("pycolmap") is None:  # not imported here, see `_colmap_worker`
        msg = 'placing photos needs COLMAP: pip install "camelsplat[poses]"'
        raise ImportError(msg)
    sizes, quarters = _look(folder, names)
    single = shared_intrinsics and len(sizes) == 1
    enough = len(names) >= LENS_PHOTOS * (1 if single else len(names))
    with tempfile.TemporaryDirectory(prefix="camelsplat-sfm-") as work:
        job = {
            "folder": str(folder.resolve()),
            "sparse": str(sparse.resolve()),
            "undistorted": None if undistorted is None else str(Path(undistorted).resolve()),
            "max_size": max_size,
            "work": work,
            "names": names,
            "quarters": quarters,
            "matching": matching,
            "mapper": mapper,
            "camera_model": camera_model or ("OPENCV" if enough else "SIMPLE_RADIAL"),
            "single_camera": single,
            "seed": seed,
        }
        (Path(work) / "job.json").write_text(json.dumps(job))
        command = [sys.executable, "-P", str(_WORKER), str(Path(work) / "job.json")]
        done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603 - our own script
        if done.returncode != 0:
            msg = f"COLMAP failed with exit code {done.returncode}:\n{done.stderr[-2000:]}"
            raise RuntimeError(msg)
        found = json.loads((Path(work) / "result.json").read_text())
    if not found["registered"]:
        msg = f"COLMAP found no two photos in {folder} that belong together: {ADVICE}"
        raise ValueError(msg)
    return Reconstruction(missing=sorted(set(names) - set(found["registered"])), **found)

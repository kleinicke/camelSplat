"""Open a scene: a COLMAP directory, or a folder of photos, which COLMAP then places."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from camelsplat.data.colmap import load_colmap, read_images
from camelsplat.data.sfm import ADVICE, PHOTO_SIZE, image_names, reconstruct

if TYPE_CHECKING:
    from camelsplat.data.scene import Scene

log = logging.getLogger(__name__)


def load_scene(path: Path | str, *, images: str = "images") -> Scene:
    """The photos of a scene with their cameras, and the points to start from.

    Args:
        path: A COLMAP scene directory (`sparse/0` and an image folder), or a folder of photos without cameras. COLMAP
            (`pip install "camelsplat[poses]"`) finds those the first time, which can take minutes, and leaves the scene
            in `path/undistorted`; after that it is reused, as is that folder of `camelsplat poses --undistort` as long
            as it has the cameras of `sparse/0`.
        images: The image folder inside `path`, such as `images_4`. Photos may also lie in `path` itself.

    Raises:
        FileNotFoundError: There is neither, or no such image folder.
        ImportError: There are photos without cameras, and COLMAP is not installed.
        RuntimeError: COLMAP could not place the photos.
        ValueError: The cameras cannot be rendered, or are not in `sparse/0/cameras.bin`.
    """
    root = Path(path)
    if masks := [root / name for name in ("masks", "mask") if (root / name).is_dir()]:
        log.warning("%s is not used: masks are not supported yet", masks[0])
    made = root / ("undistorted" if images == "images" else f"undistorted_{images}")
    placed = (made / "sparse/0/cameras.bin").exists()
    if (root / "sparse/0/cameras.bin").exists() and not (images == "images" and placed and _same_cameras(root, made)):
        beside = images == "images" and not (root / images).is_dir()  # of `camelsplat poses` on a folder of photos
        return load_colmap(root, images="." if beside else images)
    if (elsewhere := sorted((root / "sparse").glob("**/cameras.*"))) and not placed:
        msg = (
            f"{elsewhere[0]}: cameras are read from {root / 'sparse/0/cameras.bin'} only. Move the model there; "
            "`colmap model_converter --output_type BIN` makes .bin files of .txt files"
        )
        raise ValueError(msg)
    try:
        folder = photo_folder(root, images)
    except FileNotFoundError:
        if images != "images" or not placed:
            raise
    else:
        (_compare if placed else _place)(folder, made)
    return load_colmap(made)


def _same_cameras(root: Path, made: Path) -> bool:
    """Whether `made` is what `camelsplat poses --undistort` made of the model in `root`: it keeps every pose."""
    models = (read_images(folder / "sparse/0/images.bin") for folder in (root, made))
    poses, undistorted = ({name: (*q, *t) for name, _, q, t in model} for model in models)
    if poses != undistorted:
        log.warning("%s is of another run of COLMAP than %s, and not used", made, root / "sparse/0")
    return poses == undistorted


def photo_folder(root: Path, images: str = "images") -> Path:
    """Where the photos of a scene are: in `root/images`, or in `root` itself if it has no such folder.

    Raises:
        FileNotFoundError: There are none; the message says what is there instead.
    """
    folder = root if images == "images" and not (root / images).is_dir() else root / images
    if not root.is_dir() or not folder.is_dir():
        missing = folder if root.is_dir() else root
        msg = f"{missing} is a file, not a folder" if missing.exists() else f"there is no folder {missing}"
    elif not any(folder.iterdir()):
        msg = f"the folder {folder} is empty"
    elif not image_names(folder):
        msg = f"{folder} holds no photos (.jpg, .png) and no COLMAP scene (sparse/0 and an image folder)"
    else:
        return folder
    raise FileNotFoundError(msg)


def _compare(folder: Path, made: Path) -> None:
    """Say which photos of `folder` the scene `made` of them does not have, and the other way round."""
    here, placed = image_names(folder), sorted(name for name, *_ in read_images(made / "sparse/0/images.bin"))
    log.info("using the cameras of %d photos in %s", len(placed), made)
    for what, names, others in (("without a camera, not used", here, placed), ("gone, but still used", placed, here)):
        if differ := [name for name in names if name not in others]:
            log.warning("photos %s: %d (%s)", what, len(differ), ", ".join(differ[:5]) + ", ..." * (len(differ) > 5))  # noqa: PLR2004
    if here != placed:
        model, again = made.parent / "sparse/0", f"delete {made} to place all of them again"
        if model.exists():
            again = f"`camelsplat poses {made.parent} --undistort` places all of them again, and replaces {model}"
        log.warning("if photos came or went since: %s", again)


def _place(folder: Path, made: Path) -> None:
    """Make the scene `made` from photos without cameras."""
    names = image_names(folder)
    # Warnings, because they are shown without any set-up: this looks like a program that hangs.
    minutes = 23 * (len(names) / 311) ** 2 * 26 / (os.cpu_count() or 1)  # as measured, see docs/usage.md
    about = "a few minutes" if minutes < 5 else f"about {minutes:.0f} minutes"  # noqa: PLR2004
    log.warning(
        "no cameras yet: COLMAP places the %d photos first, which is needed once and takes %s", len(names), about
    )
    found = reconstruct(folder, made.parent / "colmap/0", undistorted=made, max_size=PHOTO_SIZE)
    log.warning("placed %d of %d; the scene is in %s", len(found.registered), len(names), made)
    if found.missing:
        log.warning("not placed, and not used: %s", ", ".join(found.missing))
    if 3 * len(found.registered) < 2 * len(names):
        log.warning("COLMAP could not place many of the photos, and the scene will have gaps: %s", ADVICE)

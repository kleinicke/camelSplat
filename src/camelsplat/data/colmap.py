"""Reader for COLMAP sparse models (binary `cameras.bin`, `images.bin`, `points3D.bin`).

Written from the format description in the COLMAP documentation ("Output Format": the fields of the text files, which
the binary files mirror; little-endian). The widths of the binary fields and the model numbers are those that COLMAP
writes. No dependency on pycolmap.
"""

from __future__ import annotations

import logging
import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from PIL import Image

from camelsplat.data.scene import Scene
from camelsplat.ops.reference import quat_to_rotmat

log = logging.getLogger(__name__)

_FAR = 1e4  # sizes of the scene from the origin: there a step of float32 moves a picture by about a pixel

# model id -> (name, number of parameters)
LENSES = False

CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
}
# f, cx, cy or fx, fy, cx, cy; the parameters after them are the distortion
N_PINHOLE = {"SIMPLE_PINHOLE": 3, "SIMPLE_RADIAL": 3, "RADIAL": 3, "PINHOLE": 4, "OPENCV": 4, "OPENCV_FISHEYE": 4}


def _undistorted(root: Path, model: str, params: np.ndarray) -> None:
    """Refuse a camera whose lens bends straight lines: only pinhole cameras are rendered."""
    if model == "OPENCV_FISHEYE" or np.any(params[N_PINHOLE[model] :] != 0):
        msg = (
            f"{root}: the {model} cameras have lens distortion, which is not supported. Undistort the images first: "
            "`colmap image_undistorter` (then move the files of its folder `sparse` into `sparse/0`), or "
            "`camelsplat poses --undistort` when the cameras are estimated anew"
        )
        if (root / "undistorted").is_dir():
            msg += f"; {root / 'undistorted'} looks like the result of that"
        raise ValueError(msg)


def _read(f: BinaryIO, fmt: str) -> tuple:
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_cameras(path: Path) -> dict[int, tuple[str, int, int, np.ndarray]]:
    """`camera_id -> (model, width, height, params)` from `cameras.bin`."""
    cameras = {}
    with path.open("rb") as f:
        for _ in range(_read(f, "Q")[0]):
            camera_id, model_id, width, height = _read(f, "iiQQ")
            if model_id not in CAMERA_MODELS:
                msg = f"{path}: unsupported COLMAP camera model id {model_id}"
                raise ValueError(msg)
            model, n_params = CAMERA_MODELS[model_id]
            cameras[camera_id] = (model, width, height, np.array(_read(f, f"{n_params}d")))
    return cameras


def read_images(path: Path) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    """`(name, camera_id, qvec (w, x, y, z), tvec)` per image from `images.bin`; world-to-camera poses."""
    images = []
    with path.open("rb") as f:
        for _ in range(_read(f, "Q")[0]):
            values = _read(f, "i7di")
            name = b""
            while (char := f.read(1)) != b"\x00":
                name += char
            f.seek(24 * _read(f, "Q")[0], 1)  # 2D points: x, y (double) and the 3D point id (int64)
            images.append((name.decode(), values[8], np.array(values[1:5]), np.array(values[5:8])))
    return images


def read_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions `[P, 3]` float64 and colours `[P, 3]` uint8 from `points3D.bin`."""
    xyz, rgb = [], []
    with path.open("rb") as f:
        for _ in range(_read(f, "Q")[0]):
            values = _read(f, "Q3d3Bd")
            xyz.append(values[1:4])
            rgb.append(values[4:7])
            f.seek(8 * _read(f, "Q")[0], 1)  # track: image id and 2D point index (int32 each)
    return np.array(xyz, dtype=np.float64).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3)


def load_colmap(root: Path | str, *, images: str = "images", sparse: str = "sparse/0") -> Scene:
    """Load a COLMAP scene.

    Intrinsics are rescaled to the size of the image files found in `images`, so a downscaled folder (`images_4`)
    works without further arguments. Cameras need to be free of distortion.

    Args:
        root: Scene directory.
        images: Image folder inside `root`.
        sparse: Sparse model folder inside `root`.

    Raises:
        ValueError: If a camera has distortion or its model is unsupported.
        FileNotFoundError: If there is no model in `sparse`, or an image of it is missing from the image folder.
    """
    root = Path(root)
    if not (root / sparse / "cameras.bin").exists():
        msg = f"no COLMAP model in {root / sparse} (cameras.bin, images.bin, points3D.bin)"
        raise FileNotFoundError(msg)
    cameras = read_cameras(root / sparse / "cameras.bin")
    records = sorted(read_images(root / sparse / "images.bin"), key=lambda r: r[0])
    names, viewmats, Ks, sizes, paths = [], [], [], [], []
    for name, camera_id, qvec, tvec in records:
        model, width, height, params = cameras[camera_id]
        if not LENSES:
            _undistorted(root, model, params)
        fx, fy, cx, cy = (params[0], params[0], params[1], params[2]) if N_PINHOLE[model] == 3 else params[:4]  # noqa: PLR2004
        path = root / images / name
        if not path.exists():
            # Downscaled Mip-NeRF 360 folders keep the name but may change the extension.
            candidates = sorted(path.parent.glob(path.stem + ".*"))
            if not candidates:
                msg = f"image {name!r} of the COLMAP model not found in {root / images}"
                raise FileNotFoundError(msg)
            path = candidates[0]
        with Image.open(path) as im:
            w, h = im.size
        sx, sy = w / width, h / height
        viewmat = np.eye(4)
        viewmat[:3, :3] = quat_to_rotmat(torch.from_numpy(qvec)[None])[0].numpy()
        viewmat[:3, 3] = tvec
        names.append(name)
        viewmats.append(viewmat)
        Ks.append(np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]]))
        sizes.append((w, h))
        paths.append(path)
    points_path = root / sparse / "points3D.bin"
    xyz, rgb = read_points(points_path) if points_path.exists() else (None, None)
    scene = Scene(
        names=names,
        viewmats=torch.from_numpy(np.stack(viewmats)).float(),
        Ks=torch.from_numpy(np.stack(Ks)).float(),
        sizes=sizes,
        image_paths=paths,
        points=None if xyz is None else torch.from_numpy(xyz).float(),
        point_colors=None if rgb is None else torch.from_numpy(rgb).float() / 255.0,
    )
    if 0 < _FAR * scene.extent() < float(scene.camera_centers().abs().max()):
        log.warning(
            "the cameras are so far from the origin that 32-bit numbers are too coarse for them, and the result will "
            "be blurred: subtract an offset from the model, or `colmap model_aligner --alignment_type enu`"
        )
    return scene

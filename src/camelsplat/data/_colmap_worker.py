"""COLMAP in a process of its own, started by `camelsplat.data.sfm` with a JSON job file.

PyTorch and pycolmap each bring an OpenMP runtime, and loading both into one process aborts on macOS. So this file is
run as a script and must not import camelsplat or torch, and only `run` imports pycolmap: `upright` is for others too.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

_TILT = 0.07  # the sine of 4 degrees: how far from level people hold a camera


def upright(rotations: np.ndarray, quarters: list[int] | None = None) -> np.ndarray | None:
    """Which way is up `[3]` in the world of these cameras.

    A photo is taken upright or turned by a quarter, so either the x or the y axis of its image is level, except for a
    few that are tilted. Up is the direction under which the cameras are most likely; that it is up and not down follows
    from the upright photos, whose y axis points down.

    Args:
        rotations: World to camera `[V, 3, 3]`, image y pointing down.
        quarters: How many quarter turns to the right show each photo as it was taken: phones store it on its side and
            note that.

    Returns:
        A unit vector, or `None` if a direction more than 20 degrees away explains the cameras nearly as well, as when
        all of them look the same way, or no photo is upright.
    """
    turns = np.array([[[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]]])
    axes = turns[quarters or [0] * len(rotations)] @ rotations[:, :2]
    axes = axes[:: 1 + len(axes) // 500]
    height = 1 - (2 * np.arange(10_000) + 1) / 10_000  # directions 2 degrees apart, along a spiral on the sphere
    turn, radius = np.arange(10_000) * math.pi * (3 - math.sqrt(5)), np.sqrt(1 - height**2)
    sphere = np.stack([radius * np.cos(turn), radius * np.sin(turn), height])

    def fit(up: np.ndarray) -> np.ndarray:
        """The mean log-likelihood of a camera: most are upright, some turned, few held anyhow or look straight down."""
        x, y = np.moveaxis(axes @ up, 1, 0)
        level_x, level_y = np.exp(-0.5 * (x / _TILT) ** 2), np.exp(-0.5 * (y / _TILT) ** 2)
        return np.log(0.75 * level_x * np.maximum(-y, 0) + 0.15 * level_y * np.abs(x) + 0.01).mean(axis=0)

    coarse = fit(sphere)
    near = sphere[:, np.argmax(coarse), None] + 0.05 * sphere  # and once more, 0.1 degrees apart
    near /= np.linalg.norm(near, axis=0)
    fine = fit(near)
    up = near[:, np.argmax(fine)]
    ahead = fine.max() - coarse[up @ sphere < math.cos(math.radians(20))].max()
    return up if ahead * min(len(axes), 20) > 8 else None  # noqa: PLR2004 - per camera, and few have to agree better


def turn_up(up: np.ndarray) -> np.ndarray:
    """The rotation that makes `up` the world's -y, as COLMAP's images have it: its axis times its angle `[3]`."""
    axis = np.array([up[2], 0.0, -up[0]])
    sine = np.linalg.norm(axis)
    return (axis / sine if sine > 0 else np.array([1.0, 0.0, 0.0])) * math.atan2(sine, -up[1])


def run(job: dict) -> dict:
    """Features, matching and mapping of `job`; writes the models and returns what was found."""
    import pycolmap  # noqa: PLC0415 - see above

    folder, sparse, work = Path(job["folder"]), Path(job["sparse"]), Path(job["work"])
    database, models = work / "database.db", work / "models"
    models.mkdir()
    pycolmap.set_random_seed(job["seed"])
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = job["camera_model"]
    mode = pycolmap.CameraMode.SINGLE if job["single_camera"] else pycolmap.CameraMode.PER_IMAGE
    pycolmap.extract_features(database, folder, image_names=job["names"], camera_mode=mode, reader_options=reader)
    {"exhaustive": pycolmap.match_exhaustive, "sequential": pycolmap.match_sequential}[job["matching"]](database)
    mapping = {"incremental": pycolmap.incremental_mapping, "global": pycolmap.global_mapping}[job["mapper"]]
    found = mapping(database, folder, models)
    if not found:
        return {"registered": []}
    best = max(found.values(), key=lambda model: model.num_reg_images())
    placed = [image for image in best.images.values() if image.has_pose]
    rotations = np.stack([image.cam_from_world().rotation.matrix() for image in placed])
    up = upright(rotations, [job["quarters"][image.name] for image in placed])
    if up is not None:  # only turned: COLMAP has put the middle of the cameras at the origin already
        best.transform(pycolmap.Sim3d(1.0, pycolmap.Rotation3d(turn_up(up)), np.zeros(3)))
    sparse.mkdir(parents=True, exist_ok=True)
    best.write_binary(sparse)
    if job["undistorted"]:
        target = Path(job["undistorted"])
        options = pycolmap.UndistortCameraOptions()
        options.max_image_size = job["max_size"] or -1
        pycolmap.undistort_images(target, sparse, folder, undistort_options=options)
        model = target / "sparse" / "0"  # COLMAP writes the model to `sparse`, scenes keep it in `sparse/0`
        model.mkdir(parents=True, exist_ok=True)
        for name in ("images.bin", "points3D.bin", "cameras.bin"):  # last: its presence says the scene is complete
            (target / "sparse" / name).replace(model / name)
    return {
        "registered": sorted(image.name for image in placed),
        "points": best.num_points3D(),
        "reprojection_error": best.compute_mean_reprojection_error(),
    }


if __name__ == "__main__":
    job_file = Path(sys.argv[1])
    result = run(json.loads(job_file.read_text()))
    job_file.with_name("result.json").write_text(json.dumps(result))

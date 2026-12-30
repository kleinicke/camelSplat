"""Read and write Gaussians in the common 3DGS PLY layout.

Binary little-endian vertices with the float32 properties `x y z nx ny nz f_dc_0..2 f_rest_* opacity scale_0..2
rot_0..3`: raw (pre-activation) values, quaternions as `(w, x, y, z)`, and `f_rest` stored channel by channel
(all red coefficients, then green, then blue). Viewers and other trainers read this layout; written here from
its description, with numpy only.
"""

from __future__ import annotations

from itertools import takewhile
from pathlib import Path

import numpy as np
import torch

from camelsplat.scene.gaussians import (
    SCHEMA_3DGS,
    Gaussians,
)


def _properties(n_rest: int, n_scales: int = 3) -> list[str]:
    return [
        *("x", "y", "z", "nx", "ny", "nz"),
        *(f"f_dc_{i}" for i in range(3)),
        *(f"f_rest_{i}" for i in range(3 * n_rest)),
        "opacity",
        *(f"scale_{i}" for i in range(n_scales)),
        *(f"rot_{i}" for i in range(4)),
    ]


def save_ply(gaussians: Gaussians, path: Path | str) -> None:
    """Write `gaussians` to `path`: the 3DGS layout."""
    p = {k: v.detach().cpu().to(torch.float32).numpy() for k, v in gaussians.params.items()}
    n, n_rest = p["shN"].shape[:2]
    columns = [
        p["means"],
        np.zeros((n, 3), np.float32),
        p["sh0"].reshape(n, 3),
        p["shN"].transpose(0, 2, 1).reshape(n, 3 * n_rest),
        p["opacities"][:, None],
        p["scales"],
        p["quats"],
    ]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property float {name}" for name in _properties(n_rest, p["scales"].shape[1])]
    header.append("end_header\n")
    with Path(path).open("wb") as f:
        f.write("\n".join(header).encode("ascii"))
        f.write(np.concatenate(columns, axis=1).astype("<f4").tobytes())


def load_ply(path: Path | str) -> Gaussians:
    """Read a 3DGS PLY written by this or another implementation.

    Raises:
        ValueError: If the file is not a binary little-endian PLY that begins with vertices of float properties with
            the 3DGS names. Elements after them (cameras, for example) are not read.
    """
    data = Path(path).read_bytes()
    end = data.find(b"end_header\n")
    if not data.startswith(b"ply") or end < 0:
        msg = f"{path}: not a PLY file"
        raise ValueError(msg)
    lines = data[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        msg = f"{path}: only binary little-endian PLY is supported"
        raise ValueError(msg)
    first = next((i for i, line in enumerate(lines) if line.startswith("element")), 0)
    if not lines[first].startswith("element vertex"):
        msg = f"{path}: the vertices are not the first element"
        raise ValueError(msg)
    n = int(lines[first].split()[2])
    names = []
    for line in takewhile(lambda line: not line.startswith("element"), lines[first + 1 :]):
        if line.startswith("property"):
            _, kind, name = line.split()
            if kind not in {"float", "float32"}:
                msg = f"{path}: property {name!r} has type {kind!r}, expected float"
                raise ValueError(msg)
            names.append(name)
    table = np.frombuffer(data, dtype="<f4", count=n * len(names), offset=end + len(b"end_header\n"))
    table = table.reshape(n, len(names))
    col = {name: i for i, name in enumerate(names)}

    def take(*keys: str) -> torch.Tensor:
        missing = [k for k in keys if k not in col]
        if missing:
            msg = f"{path}: missing properties {missing}"
            raise ValueError(msg)
        return torch.from_numpy(table[:, [col[k] for k in keys]].copy())

    n_rest = sum(name.startswith("f_rest_") for name in names) // 3
    rest = take(*(f"f_rest_{i}" for i in range(3 * n_rest)))
    scales, schema = ["scale_0", "scale_1", "scale_2"], SCHEMA_3DGS
    return Gaussians(
        {
            "means": take("x", "y", "z"),
            "scales": take(*scales),
            "quats": take("rot_0", "rot_1", "rot_2", "rot_3"),
            "opacities": take("opacity")[:, 0],
            "sh0": take("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :],
            "shN": rest.reshape(n, 3, n_rest).transpose(1, 2),
        },
        schema,
    )

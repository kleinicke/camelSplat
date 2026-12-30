"""Niantic's compressed SPZ format, version 3: about a tenth of the PLY size, read by most splat viewers.

The layout is that of the format description in the SPZ repository. The numbers it leaves out (the scales of colour,
size and SH, the rounding) and the packing of rotations and SH follow the library there (`load-spz.cc`, MIT,
notice below). A gzip stream holds a 16-byte header (`magic, version, count` as uint32, then `sh_degree,
fractional_bits, flags, reserved` as uint8) followed by the blocks positions, alphas, colours, scales, rotations and
SH, each over all points:

- positions: 24-bit signed fixed point per axis with `fractional_bits` = 12, fewer where a scene reaches beyond 2048;
- alpha: `sigmoid(opacity) * 255`; colour: the DC coefficient as `dc * 0.15 * 255 + 127.5`;
- scale: `(log scale + 10) * 16`; rotation: "smallest three", the index of the largest component in two bits
  and the others as a sign and 9-bit magnitude over `[0, 1/sqrt 2]`;
- SH: `x * 128 + 128` per coefficient, coefficient-major with RGB interleaved, rounded to 5 bits (degree 1)
  and 4 bits (higher), which only helps the compressor.

The file is in the RUB convention (right, up, back) while 3DGS scenes are RDF (OpenCV), so writing turns the
scene 180 degrees about x: `y` and `z` of positions and quaternion change sign, and so does every SH
coefficient that is odd in `y` and `z` together.
"""

# MIT License
#
# Copyright (c) 2025 Niantic Labs
# Copyright (c) 2025 Adobe Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path

import numpy as np
import torch

from camelsplat.scene.gaussians import SCHEMA_3DGS, Gaussians

__all__ = ["load_spz", "save_spz"]

_MAGIC = 0x5053474E
_VERSION = 3
_FRACTIONAL_BITS = 12
_COLOR_SCALE = 0.15
_SQRT1_2 = 1 / math.sqrt(2)

# Sign of each SH coefficient (degrees 1-3, 3DGS order) under the 180-degree turn about x, `(x, y, z) -> (x, -y, -z)`.
_SH_FLIP = np.array([-1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1], dtype=np.float32)


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def _quantize_sh(x: np.ndarray, bits: int) -> np.ndarray:
    bucket = 1 << (8 - bits)
    q = np.round(x * 128).astype(np.int64) + 128
    return np.clip((q + bucket // 2) // bucket * bucket, 0, 255).astype(np.uint8)


def _pack_quats(q: np.ndarray) -> np.ndarray:
    """Quaternions `(x, y, z, w)` `[N, 4]` as smallest-three words `[N]` uint32."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    largest = np.abs(q).argmax(axis=1)
    negate = np.take_along_axis(q, largest[:, None], 1)[:, 0] < 0
    word = largest.astype(np.uint32)
    for i in range(4):  # the lowest remaining index ends up in the highest field
        keep = largest != i
        negbit = ((q[:, i] < 0) ^ negate).astype(np.uint32)
        mag = np.minimum((511 * np.abs(q[:, i]) / _SQRT1_2 + 0.5).astype(np.uint32), 511)
        word = np.where(keep, (word << 10) | (negbit << 9) | mag, word)
    return word


def _unpack_quats(word: np.ndarray) -> np.ndarray:
    largest = (word >> 30).astype(np.int64)
    q = np.zeros((len(word), 4), dtype=np.float32)
    rest = word.copy()
    for i in range(3, -1, -1):
        skip = largest == i
        mag = (rest & 511).astype(np.float32)
        sign = np.where((rest >> 9) & 1, -1.0, 1.0)
        q[:, i] = np.where(skip, 0.0, sign * _SQRT1_2 * mag / 511)
        rest = np.where(skip, rest, rest >> 10)
    sq = (q**2).sum(axis=1)
    np.put_along_axis(q, largest[:, None], np.sqrt(np.maximum(0, 1 - sq))[:, None], 1)
    return q


def save_spz(gaussians: Gaussians, path: Path | str, *, antialiased: bool = False) -> None:
    """Write `gaussians` to an SPZ file (degree up to 3).

    Args:
        gaussians: The scene, in the 3DGS (OpenCV, RDF) convention.
        path: Output file.
        antialiased: Set the flag that tells viewers to render with the Mip-Splatting 2D filter.
    """
    p = {k: v.detach().cpu().float().numpy() for k, v in gaussians.params.items()}
    n = len(p["means"])
    k = p["shN"].shape[1]
    degree = {0: 0, 3: 1, 8: 2, 15: 3}[k]
    flip = np.array([1.0, -1.0, -1.0], dtype=np.float32)
    reach = max(1.0, float(np.abs(p["means"]).max(initial=0.0)))
    bits = max(0, min(_FRACTIONAL_BITS, 22 - math.floor(math.log2(reach))))  # reach * 2^bits < 2^23
    fixed = np.round(p["means"] * flip * (1 << bits)).astype(np.int64)
    positions = np.stack([(fixed >> s) & 0xFF for s in (0, 8, 16)], axis=-1).astype(np.uint8)  # [N, 3, 3]
    alphas = _u8(255 / (1 + np.exp(-p["opacities"].reshape(n))))
    colors = _u8(p["sh0"].reshape(n, 3) * (_COLOR_SCALE * 255) + 127.5)
    scales = p["scales"]
    scales = _u8((scales + 10) * 16)
    w, x, y, z = p["quats"].T  # stored (w, x, y, z); SPZ wants (x, y, z, w) turned about x
    rotations = _pack_quats(np.stack([x, -y, -z, w], axis=1)).astype("<u4")
    sh = p["shN"] * _SH_FLIP[:k, None]
    sh_bytes = np.concatenate([_quantize_sh(sh[:, :3], 5), _quantize_sh(sh[:, 3:], 4)], axis=1)
    header = struct.pack("<IIIBBBB", _MAGIC, _VERSION, n, degree, bits, 1 if antialiased else 0, 0)
    body = b"".join(a.tobytes() for a in (positions, alphas, colors, scales, rotations.view(np.uint8), sh_bytes))
    Path(path).write_bytes(gzip.compress(header + body, compresslevel=6))


def load_spz(path: Path | str) -> Gaussians:
    """Read a version 2 or 3 SPZ file into 3D Gaussians in the 3DGS (OpenCV, RDF) convention."""
    data = Path(path).read_bytes()
    if data[:4] == b"NGSP":  # from version 4 on the header is not compressed
        msg = f"{path}: SPZ version {int.from_bytes(data[4:8], 'little')} cannot be read; versions 2 and 3 can"
        raise ValueError(msg)
    data = gzip.decompress(data)
    magic, version, n, degree, bits, _, _ = struct.unpack_from("<IIIBBBB", data)
    if magic != _MAGIC or version not in (2, 3):
        msg = f"{path}: not an SPZ file of version 2 or 3"
        raise ValueError(msg)
    k = (degree + 1) ** 2 - 1
    offset = 16

    def take(count: int) -> np.ndarray:
        nonlocal offset
        out = np.frombuffer(data, np.uint8, count, offset)
        offset += count
        return out

    raw = take(n * 9).reshape(n, 3, 3).astype(np.int64)
    fixed = raw[..., 0] | (raw[..., 1] << 8) | (raw[..., 2] << 16)
    fixed = np.where(fixed & 0x800000, fixed - (1 << 24), fixed)
    flip = np.array([1.0, -1.0, -1.0], dtype=np.float32)
    means = fixed.astype(np.float32) / (1 << bits) * flip
    alpha = take(n).astype(np.float32) / 255
    opacities = np.log(np.clip(alpha, 1e-6, 1 - 1e-6) / np.clip(1 - alpha, 1e-6, None))
    sh0 = (take(n * 3).reshape(n, 3).astype(np.float32) / 255 - 0.5) / _COLOR_SCALE
    scales = take(n * 3).reshape(n, 3).astype(np.float32) / 16 - 10
    if version == _VERSION:
        q = _unpack_quats(take(n * 4).view("<u4").astype(np.uint32))
    else:
        xyz = take(n * 3).reshape(n, 3).astype(np.float32) / 127.5 - 1
        q = np.concatenate([xyz, np.sqrt(np.maximum(0, 1 - (xyz**2).sum(1)))[:, None]], axis=1)
    x, y, z, w = q.T
    quats = np.stack([w, x, -y, -z], axis=1)
    shN = (take(n * k * 3).reshape(n, k, 3).astype(np.float32) - 128) / 128 * _SH_FLIP[:k, None]
    params = {
        "means": means,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
        "sh0": sh0[:, None, :],
        "shN": shN,
    }
    return Gaussians({key: torch.from_numpy(np.ascontiguousarray(v)) for key, v in params.items()}, SCHEMA_3DGS)

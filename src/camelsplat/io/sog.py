"""PlayCanvas SOG: Gaussians as lossless WebP images in a zip, about a twentieth of the PLY size.

Written from the SOG format description on the PlayCanvas developer site. Every Gaussian is one pixel in each
property image, at the same position in all of them:

- `means_l`, `means_u`: the low and high byte of 16-bit positions, quantised per axis between `mins` and `maxs`
  after the symmetric log transform `sign(p) log(1 + |p|)`;
- `quats`: the three smaller components of the rotation in `[-1, 1] / sqrt(2)` per byte, and in alpha which one is left
  out, as `252 + index`;
- `scales`: per axis an index into a codebook of 256 log scales;
- `sh0`: per channel an index into a codebook of 256 DC coefficients, and in alpha the opacity as `255 opacity`;
- `shN_centroids`, `shN_labels`: the higher SH coefficients vector-quantised to a palette, whose entries are
  stored through a third codebook, and per Gaussian a 16-bit palette index.

This is version 2 of the format, which every viewer of it reads; SuperSplat's editor refused version 3 on 2026-12-29.
Files of version 3 can be read. There the rotation is a 24-bit exponential map, `xyz / |xyz| * angle / (pi / 2)`, the
alpha of `sh0` is `204 sqrt(opacity)`, and the palette index has 24 bits.

The codebooks are evenly spaced, the palette is fitted with k-means. Gaussians are stored in Morton order of their
position, which keeps neighbouring pixels alike and the WebP files small. Positions, rotations and SH are stored as
trained (the 3DGS convention), with no change of axes.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image

from camelsplat.scene.gaussians import SCHEMA_3DGS, Gaussians

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["load_sog", "save_sog"]

_VERSION = 2
_NEWER = 3  # is read too
_LARGEST = 65536  # palette, in version 2
_PALETTE_ROW = 64
_PART, _COARSE = 1024, 256  # palette entries that are fitted together, and clusters that sort the vectors before
_BANDS = {0: 0, 3: 1, 8: 2, 15: 3}


def _codebook(values: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """256 evenly spaced values over the range of `values`, and the index of the nearest one (uint8, same shape).

    Evenly, not fitted with k-means: that follows the many usual sizes and rounds the few large Gaussians by up to a
    factor of 48, which costs 0.5 dB (garden) to 2 dB (room) and makes the file larger.
    """
    low, high = values.min(), values.max()
    index = ((values - low) / (high - low).clamp_min(1e-12) * 255).round().to(torch.uint8)
    return np.linspace(float(low), float(high), 256, dtype=np.float32), index.cpu().numpy()


def _kmeans(vectors: torch.Tensor, size: int, iterations: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """K-means centres `[size, D]` of `vectors` `[N, D]` and the label of every vector `[N]`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    centres = vectors[torch.randperm(len(vectors), generator=g)[:size].to(vectors.device)].clone()
    chunk = max(1, (1 << 26) // max(len(centres), 1))

    def assign() -> torch.Tensor:
        return torch.cat([torch.cdist(v, centres).argmin(1) for v in vectors.split(chunk)])

    for _ in range(iterations):
        labels = assign()
        sums = torch.zeros_like(centres).index_add_(0, labels, vectors)
        counts = torch.zeros(len(centres), device=vectors.device).index_add_(
            0, labels, torch.ones(len(vectors), device=vectors.device)
        )
        centres = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], centres)
    return centres, assign()


def _palette(vectors: torch.Tensor, size: int, iterations: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A palette `[size, D]` for `vectors` `[N, D]` and the entry of every vector `[N]`.

    One k-means would compare every vector with the whole palette: for a million Gaussians half an hour on a CPU. A
    coarse one puts similar vectors next to each other instead, and every part of that order gets entries of its own.
    """
    parts = math.ceil(size / _PART)
    if parts == 1:
        return _kmeans(vectors, size, iterations, seed)
    order = _kmeans(vectors, _COARSE, iterations, seed)[1].argsort(stable=True)
    entries = torch.empty_like(order)
    centres: list[torch.Tensor] = []
    for ids, share in zip(order.tensor_split(parts), torch.arange(size).tensor_split(parts), strict=True):
        fitted, labels = _kmeans(vectors[ids], len(share), iterations, seed)
        entries[ids] = labels + int(share[0])
        centres.append(fitted)
    return torch.cat(centres), entries


def _morton(means: torch.Tensor) -> torch.Tensor:
    """Order of the points along a Z curve over their bounding box (10 bits per axis)."""
    lo, hi = means.amin(0), means.amax(0)
    q = ((means - lo) / (hi - lo).clamp_min(1e-12) * 1023).round().long()
    code = torch.zeros(len(means), dtype=torch.long, device=means.device)
    for bit in range(10):
        for axis in range(3):
            code |= ((q[:, axis] >> bit) & 1) << (3 * bit + axis)
    return code.argsort()


def _packed_rotations(quats: torch.Tensor) -> torch.Tensor:
    """Quaternions `[N, 4]` as bytes `[N, 4]`: the three smaller components, and which one is left out."""
    quats = torch.nn.functional.normalize(quats, dim=-1)
    largest = quats.abs().argmax(1, keepdim=True)
    quats = torch.where(quats.gather(1, largest) < 0, -quats, quats)
    others = torch.arange(3, device=quats.device).expand(len(quats), 3)
    others = others + (others >= largest)  # the indices without the largest one, in order
    levels = ((quats.gather(1, others) * math.sqrt(0.5) + 0.5) * 255).round().clamp(0, 255)
    return torch.cat([levels, 252 + largest], 1).to(torch.uint8)


def _rotations(pixels: np.ndarray) -> np.ndarray:
    """The inverse of `_packed_rotations`."""
    three = (pixels[:, :3] / 255.0 - 0.5) * math.sqrt(2)
    largest = pixels[:, 3:].astype(np.int64) - 252
    place = np.arange(4) - (np.arange(4) > largest)  # of each component among the three
    quats = np.take_along_axis(three, np.minimum(place, 2), 1)
    np.put_along_axis(quats, largest, np.sqrt(np.maximum(0, 1 - (three**2).sum(1, keepdims=True))), 1)
    return quats


def _rotations_3(pixels: np.ndarray) -> np.ndarray:
    """The rotations of version 3."""
    rot = (pixels[:, :3].astype(np.float64) - 128) / 127
    r = np.linalg.norm(rot, axis=1, keepdims=True)
    theta = math.pi / 2 * r
    return np.concatenate([np.cos(theta), rot * np.where(r > 0, np.sin(theta) / np.maximum(r, 1e-12), 0)], 1)


def _webp(pixels: np.ndarray, width: int, height: int) -> bytes:
    """Pixels `[n, C]` (C = 3 or 4) as a lossless RGBA WebP of `width x height`, padded with zeros."""
    image = np.zeros((width * height, 4), dtype=np.uint8)
    image[:, 3] = 255
    image[: len(pixels), : pixels.shape[1]] = pixels
    buffer = io.BytesIO()
    Image.fromarray(image.reshape(height, width, 4), "RGBA").save(buffer, "WEBP", lossless=True, exact=True)
    return buffer.getvalue()


def _bundle(path: Path | str, files: dict[str, bytes]) -> None:
    """Write `files` to a zip without their times, so that two exports of a scene are the same file."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:  # WebP is compressed already
        for name, data in files.items():
            entry = zipfile.ZipInfo(name)
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, data)


def save_sog(
    gaussians: Gaussians,
    path: Path | str,
    *,
    palette: int | None = None,
    iterations: int = 10,
    antialiased: bool = False,
    seed: int = 0,
) -> None:
    """Write `gaussians` to a bundled SOG file (a zip holding `meta.json` and the WebP images).

    Args:
        gaussians: The scene (SH degree up to 3).
        path: Output file, by convention `*.sog`.
        palette: Entries of the higher-SH palette, at most 65536; by default one per 16 Gaussians.
        iterations: K-means iterations for the palette.
        antialiased: Mark the scene as trained with the 2D antialiasing filter.
        seed: Seed of the palette initialisation.
    """
    p = {k: v.detach().float() for k, v in gaussians.params.items()}
    order = _morton(p["means"])
    p = {k: v[order] for k, v in p.items()}
    n = len(order)
    width = math.ceil(math.sqrt(n) / 4) * 4
    height = math.ceil(n / width)
    files: dict[str, bytes] = {}
    meta: dict = {"version": _VERSION, "asset": {"generator": "camelsplat"}, "count": n}
    if antialiased:
        meta["model"] = "antialiased"

    logp = p["means"].sign() * p["means"].abs().log1p()
    mins, maxs = logp.amin(0), logp.amax(0)
    q = ((logp - mins) / (maxs - mins).clamp_min(1e-12) * 65535).round().long().cpu().numpy()
    files["means_l.webp"] = _webp((q & 255).astype(np.uint8), width, height)
    files["means_u.webp"] = _webp((q >> 8).astype(np.uint8), width, height)
    meta["means"] = {"mins": mins.tolist(), "maxs": maxs.tolist(), "files": ["means_l.webp", "means_u.webp"]}

    files["quats.webp"] = _webp(_packed_rotations(p["quats"]).cpu().numpy(), width, height)
    meta["quats"] = {"files": ["quats.webp"]}

    scales = p["scales"]
    book, index = _codebook(scales)
    files["scales.webp"] = _webp(index, width, height)
    meta["scales"] = {"codebook": book.tolist(), "files": ["scales.webp"]}

    book, index = _codebook(p["sh0"].reshape(n, 3))
    opacity = torch.sigmoid(p["opacities"].reshape(n))
    alpha = (255 * opacity).round().to(torch.uint8).cpu().numpy()
    files["sh0.webp"] = _webp(np.concatenate([index, alpha[:, None]], axis=1), width, height)
    meta["sh0"] = {"codebook": book.tolist(), "files": ["sh0.webp"]}

    coeffs = p["shN"].shape[1]
    if _BANDS[coeffs] > 0:
        size = min(palette or max(1, n // 16), _LARGEST, n)
        centres, labels = _palette(p["shN"].reshape(n, -1), size, iterations, seed)
        book, index = _codebook(centres.reshape(size, coeffs, 3))
        rows = math.ceil(size / _PALETTE_ROW)
        grid = np.zeros((rows * _PALETTE_ROW, coeffs, 3), dtype=np.uint8)
        grid[:size] = index  # entry e, coefficient c is pixel ((e % 64) * coeffs + c, e // 64)
        files["shN_centroids.webp"] = _webp(grid.reshape(-1, 3), _PALETTE_ROW * coeffs, rows)
        lab = labels.cpu().numpy().astype(np.uint32)
        files["shN_labels.webp"] = _webp(
            np.stack([lab & 255, lab >> 8, np.zeros_like(lab)], 1).astype(np.uint8), width, height
        )
        meta["shN"] = {
            "count": size,
            "bands": _BANDS[coeffs],
            "codebook": book.tolist(),
            "files": ["shN_centroids.webp", "shN_labels.webp"],
        }

    _bundle(path, {"meta.json": json.dumps(meta).encode(), **files})


def load_sog(path: Path | str) -> Gaussians:
    """Read a bundled SOG file, version 2 or 3, into 3D Gaussians (in the stored, Morton order)."""
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("meta.json"))
        version = meta.get("version")
        if version not in (_VERSION, _NEWER):
            msg = f"{path}: SOG version {version}; readable are {_VERSION} and {_NEWER}"
            raise ValueError(msg)
        n = meta["count"]

        def image(name: str) -> np.ndarray:
            with Image.open(io.BytesIO(archive.read(name))) as im:
                return np.asarray(im.convert("RGBA")).reshape(-1, 4)

        lo, hi = (image(f)[:n, :3].astype(np.float64) for f in meta["means"]["files"])
        mins, maxs = np.array(meta["means"]["mins"]), np.array(meta["means"]["maxs"])
        logp = mins + (maxs - mins) * (hi * 256 + lo) / 65535
        means = np.sign(logp) * np.expm1(np.abs(logp))

        packed = image(meta["quats"]["files"][0])[:n]
        quats = _rotations(packed) if version == _VERSION else _rotations_3(packed)

        scales = np.array(meta["scales"]["codebook"])[image(meta["scales"]["files"][0])[:n, :3]]
        sh0_pixels = image(meta["sh0"]["files"][0])[:n]
        sh0 = np.array(meta["sh0"]["codebook"])[sh0_pixels[:, :3]]
        alpha = sh0_pixels[:, 3]
        opacity = np.clip(alpha / 255.0 if version == _VERSION else (alpha / 204.0) ** 2, 1e-6, 1 - 1e-6)
        shN = np.zeros((n, 0, 3))
        if "shN" in meta:
            info = meta["shN"]
            coeffs = (info["bands"] + 1) ** 2 - 1
            centroids = image(info["files"][0])[:, :3].reshape(-1, coeffs, 3)
            lab = image(info["files"][1])[:n, :3].astype(np.int64)
            high = lab[:, 2] << 16 if version == _NEWER else 0  # version 2 leaves this byte open
            shN = np.array(info["codebook"])[centroids[lab[:, 0] | lab[:, 1] << 8 | high]]

    params = {
        "means": means,
        "scales": scales,
        "quats": quats,
        "opacities": np.log(opacity / (1 - opacity)),
        "sh0": sh0[:, None, :],
        "shN": shN,
    }
    return Gaussians(
        {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in params.items()}, SCHEMA_3DGS
    )

"""Scene files: `load` and `save` choose the format by the suffix."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image

from camelsplat.io.ply import load_ply, save_ply
from camelsplat.io.sog import load_sog, save_sog
from camelsplat.io.spz import load_spz, save_spz
from camelsplat.render import resolve_device
from camelsplat.scene.gaussians import SCHEMA_3DGS, Gaussians
from camelsplat.train.mip import bake

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["load", "save"]

_READERS = {".ply": load_ply, ".spz": load_spz, ".sog": load_sog}
_WRITERS = {".ply": save_ply, ".spz": save_spz, ".sog": save_sog}
_IMAGES = {".png", ".jpg", ".jpeg"}
_SMALLEST = -20.0  # of the logarithm of a length


def _known(path: Path | str, suffixes: set[str]) -> str:
    suffix = Path(path).suffix.lower()
    if Path(path).is_dir():
        msg = f"{path} is a folder; give a file in it, such as gaussians.ply"
        raise ValueError(msg)
    if suffix not in suffixes:
        msg = f"{path}: unknown format {suffix!r}; known: {' '.join(sorted(suffixes))}"
        raise ValueError(msg)
    return suffix


def load(path: Path | str, *, device: str | torch.device = "auto") -> Gaussians:
    """Read trained Gaussians from a `.ply`, `.spz` or `.sog` file, by default onto the GPU if there is one."""
    read = _READERS[_known(path, set(_READERS))]
    try:
        gaussians = read(path)
    except Exception as e:  # whatever half a file makes of the readers and of what unpacks it
        if getattr(e, "filename", None) or str(path) in str(e):
            raise
        msg = f"{path} is damaged or incomplete ({e})"
        raise ValueError(msg) from e
    _repair(gaussians, path)
    return gaussians.to(resolve_device(device))


def _repair(gaussians: Gaussians, path: Path | str) -> None:
    """Remove rows that are not finite, as other programs write them: one would spoil the range of a whole `.sog`."""
    raw = gaussians.params.raw
    with torch.no_grad():
        raw["scales"].clamp_(min=_SMALLEST)  # -inf is the logarithm of a length of zero
    finite = [values.flatten(1).isfinite().all(1) for name, values in raw.items() if name != "opacities"]  # inf is 1
    bad = ~torch.stack(finite).all(0)
    if bad.any():
        warnings.warn(
            f"{path}: {int(bad.sum())} Gaussians have values that are no numbers and are left out", stacklevel=3
        )
        gaussians.prune(bad)


def save(what: Gaussians | Tensor, path: Path | str) -> None:
    """Write Gaussians to a `.ply`, `.spz` or `.sog` file, or an image `[H, W, 3]` in `[0, 1]` to `.png` or `.jpg`.

    An image is cut at 0 and 1: what is brighter becomes white. Scale depth and the like yourself before.
    The formats hold the attributes of 3DGS. Attributes of your own are lost, with a warning: `torch.save(gaussians,
    path)` keeps them, for `torch.load(path, weights_only=False)`.
    """
    if not isinstance(what, Gaussians):
        _known(path, _IMAGES)
        pixels = (what.detach().clamp(0, 1) * 255).round().cpu().numpy().astype(np.uint8)
        Image.fromarray(pixels).save(path)
        return
    write = _WRITERS[_known(path, set(_WRITERS))]
    own = [name for name in what.params if name not in {a.name for a in SCHEMA_3DGS}]
    if own:
        warnings.warn(f"{path} does not hold your own attributes: {', '.join(own)}", stacklevel=2)
    if "filter3d" in what.buffers:  # of training with `mip`: a file holds plain Gaussians, it goes into the scales
        what = what.copy()
        bake(what)
    write(what, path)

"""camelSplat: Gaussian splatting that is fast, short to read and easy to change."""

from camelsplat import compat, strategies
from camelsplat.data.load import load_scene
from camelsplat.data.scene import Scene
from camelsplat.data.view import View
from camelsplat.eval.protocols import evaluate
from camelsplat.io import load, save
from camelsplat.recipe import fit
from camelsplat.render import render
from camelsplat.scene.gaussians import (
    Gaussians,
    from_points,
)
from camelsplat.train.loss import image_loss
from camelsplat.train.run import Run

__version__ = "0.1.0"

__all__ = [
    "Gaussians",
    "Run",
    "Scene",
    "View",
    "compat",
    "evaluate",
    "fit",
    "from_points",
    "image_loss",
    "load",
    "load_scene",
    "render",
    "save",
    "strategies",
]

"""The settings of a training run: what `Run` and `fit` take, and what the run makes of it."""

from __future__ import annotations

import difflib
import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import torch

    from camelsplat.train.dropout import Dropout
    from camelsplat.train.mip import Mip3DFilter
    from camelsplat.train.refine import AppearanceCorrection, BilateralGrid, PoseRefinement
    from camelsplat.train.schedule import ResolutionSchedule

# The extent of a scene in the unit of length that settings of MCMC and of the camera refinement are given in. COLMAP's
# unit is arbitrary. gsplat's trainer, where those of MCMC are from, shrinks every scene until the median distance
# between a camera and the point they all look at is 1; the extent is then 1.2 to 1.4 on the scenes of Mip-NeRF 360.
EXTENT = 1.3


class Settings(TypedDict, total=False):
    """What `Run` and `fit` take beyond their named arguments.

    The defaults are those of 3DGS (Kerbl et al. 2023) and, where the paper names no number, of gsplat's trainer: the
    last learning rate of the means, the first opacities, and what MCMC starts from. `average` is ours.

    Attributes:
        device: Torch device; `"auto"` is CUDA if there is a GPU, else the CPU.
        sh_degree: Highest SH degree.
        sh_degree_interval: The active SH degree grows by one every this many steps (1000; in a run shorter than 30,000
            steps earlier, in proportion). 0 trains all of them from the first step.
        ssim_weight: Weight of `1 - SSIM` in the usual loss (0.2). A loss of your own has its own.
        means_lr_final: The means' learning rate decays exponentially to this fraction of its start value (0.01).
        background: Colour behind the Gaussians (black).
        deterministic: Sum gradients in fixed point and keep Adam's moments in 32 bits, so that two runs with the same
            seed on the same device are bit-identical, whether one of them is looked at, saved or continued from a
            checkpoint. Slower, and takes more memory. (On the CPU they are without it.)
        cache_images: Keep the photos on the device (as stored, uint8 for image files). Otherwise they stay in main
            memory, pinned for a CUDA device, and one is uploaded per step.
        init_opacity: Opacity of the Gaussians made from the point cloud: 0.1, for MCMC 0.5.
        init_scale: Their scales, as a multiple of the distance to the nearest points: 1, for MCMC 0.1.
        pose_opt: Refine the cameras; `run.views()` hands out the refined ones, and `run.scene` has them.
        appearance: Learn a colour correction of every photo: `"affine"` is one transform per photo, `"bilateral"` a
            grid of them. A loss of your own applies it with `run.corrected`.
        dropout: Hide this share of the Gaussians at random at each step, against overfitting.
        mip: The 2D and 3D filters of Mip-Splatting.
        average: The result is the mean of the Gaussians over this last part of the run (0.05), which has less noise
            than those of the last step; 0 for the last step's.
        resolution_schedule: Start with photos this many times smaller (DashGaussian).
        resolution_until: Full size from this step; if omitted, halfway through densification.
    """

    device: torch.device | str
    sh_degree: int
    sh_degree_interval: int | None
    ssim_weight: float
    means_lr_final: float
    background: tuple[float, float, float]
    deterministic: bool
    cache_images: bool
    init_opacity: float | None
    init_scale: float | None
    pose_opt: bool
    appearance: Literal["affine", "bilateral"] | None
    dropout: float
    mip: bool
    average: float
    resolution_schedule: float | None
    resolution_until: int | None


@dataclass
class TrainConfig:
    """The settings of a run, resolved: `device` and `backend` say what it runs on. See `Settings`.

    An option can also be an object, such as `PoseRefinement(lr=1e-5)` for `pose_opt`; the run works on a copy.
    """

    steps: int = 30_000
    seed: int = 0
    backend: str = "auto"
    device: torch.device | str = "auto"
    sh_degree: int = 3
    sh_degree_interval: int | None = None
    ssim_weight: float = 0.2
    means_lr_final: float = 0.01
    background: tuple[float, float, float] = (0.0, 0.0, 0.0)
    deterministic: bool = False
    cache_images: bool = True
    init_opacity: float | None = None
    init_scale: float | None = None
    pose_opt: bool | PoseRefinement = False
    appearance: Literal["affine", "bilateral"] | AppearanceCorrection | BilateralGrid | None = None
    dropout: float | Dropout = 0.0
    mip: bool | Mip3DFilter = False
    average: float = 0.05
    resolution_schedule: float | ResolutionSchedule | None = None
    resolution_until: int | None = None

    def active_sh_degree(self, step: int) -> int:
        """The highest SH degree that is trained at `step`."""
        if self.sh_degree_interval == 0:
            return self.sh_degree
        every = self.sh_degree_interval or max(1, min(1000, self.steps // 30))
        return min(self.sh_degree, step // every)

    def __post_init__(self) -> None:
        """Refuse a run without a step."""
        if self.steps < 1:
            msg = f"a run has 1 step or more, not {self.steps}"
            raise ValueError(msg)


def known(
    settings: Mapping[str, object], run: Callable[..., object], strategies: Mapping[str, Callable[..., object]]
) -> None:
    """Refuse a setting that does not exist, and name the strategy that has it, or what comes closest."""
    names = [
        *Settings.__annotations__,
        *list(inspect.signature(run).parameters)[1:-1],
    ]  # without `self` and `**settings`
    for name in settings:
        if name not in Settings.__annotations__:
            if owner := next((s for s in strategies if name in inspect.signature(strategies[s]).parameters), None):
                msg = f"{name!r} is a setting of a strategy: strategy=strategies.{owner}({name}=...)"
                raise TypeError(msg)
            close = difflib.get_close_matches(name, names, n=1, cutoff=0.0)[0]
            msg = f"there is no setting {name!r}; did you mean {close!r}? All: {', '.join(names)}"
            raise TypeError(msg)

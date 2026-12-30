"""The result of a run as a mean over its last steps instead of the last step alone."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor

    from camelsplat.train.run import Run

EVERY = 10  # steps between two sets that are added
SAFE = 0.9  # of the memory of a GPU: some of it is always lost between the arrays


class Average:
    """Replace the last set of Gaussians by its mean over the last `share` of the run.

    Every step follows one photo, so the last set is off the best one by the noise of the last few; the mean is much
    less (averaged stochastic gradient descent, Polyak and Juditsky 1992). Training itself is not changed: until the
    last step the run is what it is without. If the set changes on the way, by a rule or a reset, the mean starts again.

    It needs memory for one more copy of the parameters, 0.22 GiB per million Gaussians with three colour degrees. If
    the GPU may not have that much left, the copy is kept in main memory, which is slower.

    Args:
        share: Part of the run that is averaged, in `(0, 1)`.
    """

    def __init__(self, share: float = 0.05) -> None:
        """See the class."""
        if not 0.0 < share < 1.0:
            msg = f"the part of the run to average must be between 0 and 1, got {share}"
            raise ValueError(msg)
        self.share = share
        self._count = 0
        self._mean: dict[str, Tensor] = {}

    def setup(self, run: Run) -> None:
        """Nothing depends on the run."""

    @torch.no_grad()
    def after_step(self, run: Run) -> None:
        """Add the set of this step to the mean if it is one of them; after the last step write the mean into it."""
        last = run.step == run.steps
        if run.step <= (1.0 - self.share) * run.steps or (run.step % EVERY and not last):
            return
        self._count += 1
        params = run.gaussians.params
        if self._count == 1 and not last:  # the last set alone is its own mean
            home = params.raw["means"].device if _has_room(params.raw.values()) else "cpu"
            self._mean = {name: value.detach().to(home, copy=True) for name, value in params.items()}
        for name, mean in self._mean.items():
            mean.lerp_(params[name].to(mean.device), 1.0 / self._count)
        if last:
            for name, mean in self._mean.items():
                run.gaussians.params.raw[name].copy_(mean)
            self.forget()

    def forget(self) -> None:
        """The set changes: start again."""
        self._count, self._mean = 0, {}

    def state_dict(self) -> dict[str, Any]:
        """The mean so far."""
        return {"count": self._count, "mean": self._mean}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore `state_dict()`."""
        self._count, self._mean = state["count"], dict(state["mean"])


def _has_room(params: Iterable[Tensor]) -> bool:
    """Whether a copy of `params` fits next to the most that the training has needed so far."""
    params = list(params)
    device = params[0].device
    if device.type != "cuda":
        return True
    ours = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)
    size = sum(p.numel() * p.element_size() for p in params)
    return torch.cuda.max_memory_allocated(device) + size < SAFE * ours

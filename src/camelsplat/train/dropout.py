"""Hiding random Gaussians during training, against overfitting.

Many Gaussians and few photos per Gaussian let single Gaussians explain single photos: the training photos get better
and every other view gets worse. If a random share is missing at each step, no photo can lean on one Gaussian. The idea
is dropout's, known for splatting from training with few views; this file is written from that idea alone. On
the nine Mip-NeRF 360 scenes, which have many photos, it gives nothing at a million Gaussians; at three million a rate
of 0.1 gave 0.26 dB.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from torch import Tensor

    from camelsplat.train.run import Run

HIDDEN = -15.0  # logit of an opacity that contributes nothing


class Dropout:
    """Leave a random `share` of the Gaussians out of every step.

    With some Gaussians missing the others learn to be a little too opaque, so after the last step all opacities are
    multiplied by the share that was shown. Files and scores of an unfinished run are without this correction.

    The stored opacities stay as they are: a render of the step gets a copy, `shown`.

    Args:
        share: Part of the Gaussians to hide at each step, in `(0, 1)`.
    """

    def __init__(self, share: float = 0.1) -> None:
        """See the class."""
        if not 0.0 < share < 1.0:
            msg = f"the share of hidden Gaussians must be between 0 and 1, got {share}"
            raise ValueError(msg)
        self.share = share
        self._rng = torch.Generator()
        self._before = self._rng.get_state()  # the draw of this step
        self._drawn: tuple[Tensor, torch.nn.Parameter] | None = None

    def setup(self, run: Run) -> None:
        """Seed the generator on the device of the Gaussians."""
        self._rng = torch.Generator(run.gaussians.device).manual_seed(run.config.seed)

    def shown(self, opacities: Tensor) -> torch.nn.Parameter:
        """The logits `[N]` with those of this step's share hidden, as a leaf; drawn once per step."""
        if self._drawn is None:
            self._before = self._rng.get_state()
            hidden = torch.rand(len(opacities), device=opacities.device, generator=self._rng) < self.share
            # Whole tensors rather than indices: the number hidden differs per step, and each new size of a temporary
            # would stay in PyTorch's cache.
            self._drawn = hidden, torch.nn.Parameter(opacities.detach().masked_fill(hidden, HIDDEN))
        return self._drawn[1]

    def clear_gradient(self) -> None:
        """Forget the gradient of a loss that no step was taken for."""
        if self._drawn is not None:
            self._drawn[1].grad = None

    def merge_gradient(self, opacities: Tensor) -> None:
        """Add the gradient of `shown` to that of the stored logits."""
        grad = None if self._drawn is None else self._drawn[1].grad
        if grad is not None:
            opacities.grad = grad if opacities.grad is None else opacities.grad + grad

    @torch.no_grad()
    def write_back(self, opacities: Tensor) -> None:
        """Take over what the kernels made of `shown`, except for the hidden ones."""
        if self._drawn is not None:
            opacities.copy_(torch.where(self._drawn[0], opacities, self._drawn[1]))

    @torch.no_grad()
    def after_step(self, opacities: Tensor, *, last: bool) -> None:
        """Draw anew for the next step; after the last one scale the opacities to what the photos saw on average."""
        self._drawn = None
        if last:
            opacities.copy_(torch.logit(torch.sigmoid(opacities) * (1.0 - self.share), eps=1e-7))

    def forget(self) -> None:
        """The set changes: draw anew."""
        self._drawn = None

    def state_dict(self) -> dict[str, Any]:
        """The generator's state, so a resumed run goes on with the same draws, also from the middle of a step."""
        return {"rng": self._rng.get_state() if self._drawn is None else self._before}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore `state_dict()`."""
        self._rng.set_state(state["rng"].cpu())
        self._drawn = None

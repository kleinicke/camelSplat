"""The recipe of `camelsplat train`, for Python: `camelsplat.fit(scene)`.

import camelsplat as cs
train, test = cs.load_scene("garden", images="images_4").split()
gaussians = cs.fit(train)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from camelsplat.train.run import Run

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from torch import Tensor

    from camelsplat.data.scene import Scene
    from camelsplat.data.view import View
    from camelsplat.scene.gaussians import Gaussians


def fit(
    scene: Scene,
    *,
    loss: Callable[[Run, View], Tensor | Mapping[str, Tensor]] | None = None,
    progress: bool | Callable[[Run], None] = True,
    **as_run: Any,  # noqa: ANN401 - the arguments of `Run`, which names an unknown one
) -> Gaussians:
    """Train a scene as `camelsplat train` does.

        def loss(run, view):
            out = run.render(view)
            return cs.image_loss(out.image, view.image) + 0.01 * run.gaussians.get("scales").mean()

    Args:
        scene: The training photos (`Scene.split` holds some out for scoring).
        loss: What to minimise, for one view: renders what it needs with `run.render`, and returns a number or a dict of
            named terms. The loss of 3DGS if omitted.
        progress: One line per 1,000 steps on stderr, or a function that is called with the run after every step, or
            False for silence.
        **as_run: Everything `Run` takes: `strategy`, `budget`, `steps`, `gaussians`, `learn`, `backend`, `seed` and the
            fields of `camelsplat.train.settings.Settings`.

    Returns:
        The trained Gaussians, on the device they were trained on.
    """
    run = Run(scene, **as_run)
    run.train(loss, progress=progress)
    return run._release()  # noqa: SLF001 - `fit` is part of the run

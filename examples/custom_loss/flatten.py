"""A loss term of your own: push every Gaussian towards a flat disc.

    python examples/custom_loss/flatten.py

Trains the built-in synthetic scene twice on the CPU, once as it is and once with the term, and prints what the term
changed. Nothing in the library is touched: the loss is a function that is given to `camelsplat.fit`.
"""

from __future__ import annotations

import argparse
import time
from typing import TYPE_CHECKING, Any

import torch

import camelsplat as cs
from camelsplat.data.synthetic import synthetic_scene

if TYPE_CHECKING:
    from torch import Tensor


def flatness(gaussians: cs.Gaussians) -> Tensor:
    """The term: the mean ratio of the shortest to the longest axis, 1 for balls and 0 for perfectly flat discs.

    A surface is locally a plane, so a Gaussian that lies on one should be a disc: one axis much shorter than the
    other two. The photos alone do not ask for that. The ratio (not the shortest axis itself) keeps the term from
    shrinking the Gaussians as a whole.
    """
    scales = gaussians.get("scales")  # lengths `[N, 3]`
    return (scales.amin(dim=-1) / scales.amax(dim=-1)).mean()


def flat(scene: cs.Scene, *, weight: float = 0.05, **settings: Any) -> cs.Gaussians:  # noqa: ANN401
    """The recipe: `camelsplat.fit` with the usual loss plus `weight` times the term."""

    def loss(run: cs.Run, view: cs.View) -> dict[str, Tensor]:
        image = run.corrected(run.render(view).image, view)  # as it is, unless `appearance` is on
        return {"image": cs.image_loss(image, view.image), "flat": weight * flatness(run.gaussians)}

    return cs.fit(scene, loss=loss, **settings)


def main(argv: list[str] | None = None) -> dict[str, dict[str, float]]:
    """Run both trainings and print the comparison; returns the numbers by run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--size", type=int, default=48, help="image width and height (px)")
    parser.add_argument("--weight", type=float, default=0.05, help="weight of the term")
    args = parser.parse_args(argv)
    start = time.perf_counter()

    scene, _ = synthetic_scene(n_views=12, size=args.size)
    train, test = scene.split()  # holds out every 8th view
    strategy = cs.strategies.classic(start=100, every=50, stop=args.steps // 2)
    # without `device`: the GPU, if there is one
    settings: dict[str, Any] = {"strategy": strategy, "steps": args.steps, "sh_degree": 1, "device": "cpu"}
    settings["progress"] = False
    trained = {"baseline": cs.fit(train, **settings), "with flatness": flat(train, weight=args.weight, **settings)}
    runs = {}
    for name, gaussians in trained.items():
        scores = cs.evaluate(gaussians, test)
        with torch.no_grad():
            runs[name] = {"flatness": float(flatness(gaussians)), **scores}

    print(f"{'':15}{'flatness':>10}{'PSNR':>8}{'SSIM':>8}")
    for name, run in runs.items():
        print(f"{name:15}{run['flatness']:>10.3f}{run['psnr']:>8.2f}{run['ssim']:>8.3f}")
    before, after = (run["flatness"] for run in runs.values())
    print(f"flatness {before:.3f} -> {after:.3f} ({after / before - 1:+.0%}) in {time.perf_counter() - start:.0f} s")
    return runs


if __name__ == "__main__":
    main()

"""Named evaluation protocols: the exact way a published number is measured, as code.

Papers on the same dataset differ in resolution, split, LPIPS backbone and whether the renders
are quantised to 8 bit before scoring; numbers measured differently do not compare. A protocol pins all of that
under a name. Every result camelSplat reports carries the protocol name, and a protocol counts as `validated`
only once published numbers have been reproduced with it, by the method they belong to or by the same rule.

The 3DGS paper states the scenes, the split and the metrics. The image folders of Mip-NeRF 360 and the 8-bit renders are
described in NerfBaselines (Kulhanek and Sattler 2024, section 4), the `[0, 1]` inputs of LPIPS in gsplat's trainer.

All names are declared from the start so methods and result files can refer to them; the ones that are not
implemented yet raise instead of approximating.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from camelsplat.data.scene import Scene, split_every_nth
from camelsplat.eval.metrics import Lpips, psnr, ssim
from camelsplat.render import render
from camelsplat.scene.gaussians import Gaussians

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from camelsplat.data.view import View

log = logging.getLogger(__name__)

MIPNERF360_OUTDOOR = ("bicycle", "flowers", "garden", "stump", "treehill")
MIPNERF360_INDOOR = ("room", "counter", "kitchen", "bonsai")


class ProtocolNotImplementedError(NotImplementedError):
    """The protocol is declared but its evaluation is not implemented yet."""


@dataclass(frozen=True)
class Protocol:
    """One evaluation protocol.

    Attributes:
        name: Registry key, written into every result.
        dataset: Dataset it applies to.
        summary: What it pins, in one or two sentences.
        metrics: Names of the reported metrics.
        implemented: Whether camelSplat can run it.
        validated: The published numbers it was compared with, and what came out (`None` until that happened).
        split: `Scene -> (train indices, test indices)`.
        quantize: Round renders to 8 bit before scoring, as scoring from saved PNG files does.
        lpips_net: LPIPS backbone, if LPIPS is part of the protocol.
        lpips_normalize: Whether images are mapped to `[-1, 1]` before LPIPS.
    """

    name: str
    dataset: str
    summary: str
    metrics: tuple[str, ...]
    implemented: bool = False
    validated: str | None = None
    split: Callable[[Scene], tuple[list[int], list[int]]] | None = None
    quantize: bool = False
    lpips_net: str | None = None
    lpips_normalize: bool = False


def mipnerf360_image_folder(scene_name: str) -> str:
    """Image folder of a Mip-NeRF 360 scene under this protocol: outdoor scenes at 1/4, indoor at 1/2."""
    if scene_name in MIPNERF360_OUTDOOR:
        return "images_4"
    if scene_name in MIPNERF360_INDOOR:
        return "images_2"
    msg = f"not a Mip-NeRF 360 scene: {scene_name!r}"
    raise ValueError(msg)


PROTOCOLS: dict[str, Protocol] = {
    p.name: p
    for p in (
        Protocol(
            name="mipnerf360",
            dataset="Mip-NeRF 360",
            summary=(
                "Novel-view synthesis as in the 3DGS paper: the dataset's downscaled folders (outdoor images_4, "
                "indoor images_2), every 8th name-sorted image held out, renders quantised to 8 bit, mean "
                "per-image PSNR, SSIM (window 11) and LPIPS-VGG on [0, 1] inputs."
            ),
            metrics=("psnr", "ssim", "lpips"),
            implemented=True,
            split=lambda scene: split_every_nth(len(scene), 8),
            quantize=True,
            lpips_net="vgg",
            lpips_normalize=False,
            validated="PERF-GS, nine scenes: 27.40 and 27.90 dB published, 27.40 and 27.89 dB with it (2026-12-29)",
        ),
        Protocol(
            name="tnt-nvs",
            dataset="Tanks and Temples (truck, train)",
            summary=(
                "Novel-view synthesis as in the 3DGS paper: the two scenes of its data release at their stored "
                "resolution, every 8th name-sorted image held out, renders quantised to 8 bit, mean per-image "
                "PSNR, SSIM (window 11) and LPIPS-VGG on [0, 1] inputs."
            ),
            metrics=("psnr", "ssim", "lpips"),
            implemented=True,
            split=lambda scene: split_every_nth(len(scene), 8),
            quantize=True,
            lpips_net="vgg",
            lpips_normalize=False,
            validated="3DGS: 25.19 and 21.10 dB published, `classic` 25.46 and 21.90 dB (2026-12-29)",
        ),
        Protocol(
            name="deepblending",
            dataset="Deep Blending (drjohnson, playroom)",
            summary=(
                "Novel-view synthesis as in the 3DGS paper: the two scenes of its data release at their stored "
                "resolution, every 8th name-sorted image held out, renders quantised to 8 bit, mean per-image "
                "PSNR, SSIM (window 11) and LPIPS-VGG on [0, 1] inputs."
            ),
            metrics=("psnr", "ssim", "lpips"),
            implemented=True,
            split=lambda scene: split_every_nth(len(scene), 8),
            quantize=True,
            lpips_net="vgg",
            lpips_normalize=False,
            validated="3DGS: 28.77 and 30.04 dB published, `classic` 29.25 and 30.19 dB (2026-12-29)",
        ),
    )
}


def get_protocol(name: str) -> Protocol:
    """Look up a protocol by name."""
    if name not in PROTOCOLS:
        msg = f"unknown protocol {name!r}; known: {sorted(PROTOCOLS)}"
        raise KeyError(msg)
    return PROTOCOLS[name]


def evaluate(
    gaussians: Gaussians | Callable[[View], Tensor],
    test: Scene,
    *,
    protocol: str = "mipnerf360",
    lpips: bool = False,
    **as_render: Any,  # noqa: ANN401 - see `camelsplat.render.render`
) -> dict[str, float]:
    """Mean scores over held-out photos, measured as a named protocol does it.

    Args:
        gaussians: The trained set, or a function `draw(view) -> image` `[H, W, 3]` if there is more to it. A set that
            `mip` trained is rendered with both of its filters; read from a file, it needs `antialiased=True` for that.
        test: The held-out photos (the second part of `Scene.split`).
        protocol: `"mipnerf360"` and others: `camelsplat protocols` lists what each one pins.
        lpips: Compute LPIPS too, if the protocol has it (needs `pip install "camelsplat[lpips]"`). A result without it
            is marked by the missing key, never by a substitute.
        **as_render: For `camelsplat.render`: what training had, such as another `background`.

    Raises:
        ProtocolNotImplementedError: The protocol is only declared, or scores something else.
    """
    rules = get_protocol(protocol)
    if not rules.implemented or "psnr" not in rules.metrics:
        msg = f"protocol {protocol!r} has no image evaluation: {rules.summary}"
        raise ProtocolNotImplementedError(msg)
    if len(test) == 0:
        msg = "there are no held-out photos to score"
        raise ValueError(msg)
    if isinstance(gaussians, Gaussians):
        # The filter among the buffers is what training with `mip` leaves; its other half belongs to every render.
        options: dict[str, Any] = {"antialiased": "filter3d" in gaussians.buffers} | as_render
        draw = lambda view: render(gaussians, view, **options).image  # noqa: E731
    elif as_render:
        msg = f"{sorted(as_render)}: a function draws as it likes"
        raise TypeError(msg)
    else:
        draw = gaussians
    net: Lpips | None = None
    sums: dict[str, float] = {}
    with torch.no_grad():
        for i in range(len(test)):
            image = draw(test.view(i)).clamp(0.0, 1.0)
            if rules.quantize:
                image = torch.round(image * 255.0) / 255.0
            target = test.image(i, image.device, image.dtype)
            scores = {"psnr": psnr(image, target), "ssim": ssim(image, target)}
            if lpips and rules.lpips_net is not None:
                try:
                    net = net or Lpips(rules.lpips_net, normalize=rules.lpips_normalize, device=image.device)
                    scores["lpips"] = net(image, target)
                except torch.OutOfMemoryError:  # it needs more than the training, whose result must not be lost
                    log.warning("no LPIPS: the GPU has no room for it at %d x %d pixels", *test.sizes[i])
                    lpips = False
            sums = {name: sums.get(name, 0.0) + float(score) for name, score in scores.items()}
    return {name: total / len(test) for name, total in sums.items()}

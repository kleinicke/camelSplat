"""`camelsplat check`: what works on this machine, and for what does not, the one line that fixes it.

A new installation has several things that may or may not be there: a GPU that PyTorch can use, the CUDA kernels, the
optional packages behind LPIPS, the viewer and camera estimation. This module looks at all of them up front and trains
the built-in scene for a few steps on every tier that should work.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import time
from dataclasses import dataclass
from typing import Any

import torch

from camelsplat import _kernels
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.train.run import Run

__all__ = ["Finding", "check", "format_findings", "smoke_train"]

LIBRARY = "splat"  # the kernel library of the cuda and fused tiers
TESTED = {(7, 5), (8, 6), (8, 9), (12, 0)}  # of the cards that have run the tests: RTX 20, 30, 40, 50
EXTRAS = (  # module, the extra that brings it, what needs it
    ("lpips", "lpips", "LPIPS in the novel-view protocols (--lpips)"),
    ("viser", "view", "the scene in the browser (camelsplat view)"),
    ("pycolmap", "poses", "scenes from photos alone (camelsplat train PHOTOS, camelsplat poses)"),
)


@dataclass
class Finding:
    """One line of the report.

    Attributes:
        name: What was looked at.
        state: `"ok"`, `"optional"` (a package that is not installed, for something extra), `"missing"` (a GPU: a lot is
            unavailable without it) or `"failed"` (should work and does not).
        text: What was found, and otherwise what to do.
    """

    name: str
    state: str
    text: str


def smoke_train(
    device: str,
    backend: str,
    *,
    steps: int = 60,
    **settings: Any,  # noqa: ANN401
) -> tuple[float, float, float]:
    """Train the built-in scene for `steps` steps; `settings` are those of `Run`.

    Returns:
        The mean loss of the first and of the last five steps, and the steps per second (after the first step,
        which loads and compiles).
    """
    scene, _ = synthetic_scene()
    run = Run(scene, strategy="classic", steps=steps, device=device, backend=backend, **settings)
    losses: list[float] = []
    started: list[float] = []

    def progress(run: Run) -> None:
        losses.append(float(run.losses["loss"]))
        if not started:
            started.append(time.perf_counter())

    run.train(progress=progress)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    rate = (steps - 1) / max(time.perf_counter() - started[0], 1e-9)
    return sum(losses[:5]) / 5, sum(losses[-5:]) / 5, rate


def _trained(name: str, device: str, backend: str, **config: Any) -> Finding:  # noqa: ANN401
    try:
        first, last, _ = smoke_train(device, backend, **config)  # the rate of 150 Gaussians says nothing
    except Exception as e:  # noqa: BLE001 - whatever stops a first run is what this report is for
        reason = (str(e).splitlines() or [""])[0]
        return Finding(name, "failed", f"{type(e).__name__}: {reason}")
    if not last < first:
        return Finding(name, "failed", f"the loss did not fall in 60 steps ({first:.4f} -> {last:.4f})")
    return Finding(name, "ok", f"60 steps on the built-in scene, loss {first:.3f} -> {last:.3f}")


def _device() -> tuple[Finding, str | None]:
    """The device line, and the accelerator's torch name if there is one."""
    if torch.cuda.is_available():
        memory = torch.cuda.get_device_properties(0).total_memory / 2**30
        text = f"{torch.cuda.get_device_name(0)}, {memory:.0f} GB, CUDA {torch.version.cuda} in PyTorch"
        return Finding("device", "ok", text), "cuda"
    if torch.backends.mps.is_available():
        text = "Apple GPU (--device mps): the reference tier, for small scenes; the kernels need an NVIDIA GPU"
        return Finding("device", "ok", text), "mps"
    text = f"{_kernels.no_cuda_reason()}. Without a GPU only the built-in scene and very small ones train"
    return Finding("device", "missing", text), None


def _kernel_library() -> Finding:
    try:
        _kernels.load_module(LIBRARY, "cuda")
    except (_kernels.KernelUnavailableError, OSError) as e:
        return Finding("kernels", "failed", e.reason if isinstance(e, _kernels.KernelUnavailableError) else str(e))
    text = f"library {LIBRARY!r} loads on this GPU"
    if torch.cuda.get_device_capability() not in TESTED:
        text += "; built for this generation, but not tested on one yet: please report what does not work"
    return Finding("kernels", "ok", text)


def _extras() -> list[Finding]:
    found = []
    for module, extra, purpose in EXTRAS:
        if importlib.util.find_spec(module) is None:
            found.append(Finding(module, "optional", f'for {purpose}: pip install "camelsplat[{extra}]"'))
        else:
            try:
                version = importlib.metadata.version(module)
            except importlib.metadata.PackageNotFoundError:  # a distribution named otherwise than its module
                version = "installed"
            found.append(Finding(module, "ok", f"{version}, for {purpose}"))
    return found


def check(*, train: bool = True) -> list[Finding]:
    """Look at the installation; with `train` also run a short training on every tier that should work.

    Returns:
        The findings in the order of the report. Any `failed` among them means that a run would fail too.
    """
    from camelsplat import __version__  # noqa: PLC0415 - the package imports this module's users

    versions = f"camelsplat {__version__}, Python {platform.python_version()}, PyTorch {torch.__version__}"
    device, accelerator = _device()
    findings = [Finding("versions", "ok", versions), device]
    kernels = None
    if accelerator == "cuda":
        kernels = _kernel_library()
        findings.append(kernels)
    findings += _extras()
    if train:
        findings.append(_trained("train, reference tier (cpu)", "cpu", "reference"))
        if accelerator == "mps":
            findings.append(_trained("train, reference tier (mps)", "mps", "reference"))
        if kernels is not None and kernels.state == "ok":
            findings.append(_trained("train, fused tier (cuda)", "cuda", "fused"))
    return findings


def format_findings(findings: list[Finding]) -> str:
    """The report: one line per finding, and what this machine is ready for."""
    marks = {"ok": "ok      ", "optional": "optional", "missing": "missing ", "failed": "FAILED  "}
    width = max(len(f.name) for f in findings)
    lines = [f"{marks[f.state]}  {f.name:{width}}  {f.text}" for f in findings]
    state = {f.name: f.state for f in findings}
    if "failed" in state.values():
        lines.append("\nSomething that should work does not: see the FAILED lines.")
        return "\n".join(lines)
    ready = []
    if state.get("train, fused tier (cuda)", state.get("kernels")) == "ok":  # with --no-train there is no first
        ready.append("training real scenes on the GPU (camelsplat train PHOTOS)")
    else:
        ready.append("the built-in scene on the reference tier (camelsplat train --synthetic --steps 300)")
    lines.append("\nReady for: " + "; ".join(ready) + ".")
    return "\n".join(lines)

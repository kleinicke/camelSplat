"""Every experiment of `docs/experiments.md` runs as it stands there, on a small scene and on the backend it names.

In plain PyTorch, with stand-ins for the kernels, which show what a step asks of a GPU, and on the GPU if there is one.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import torch

import camelsplat as cs
from camelsplat import recipe
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.ops import cuda
from camelsplat.train import loss
from camelsplat.train import run as run_module
from fakes import FakeKernels

DOC = (Path(__file__).parents[1] / "docs" / "experiments.md").read_text()
STEPS = 12
SMALLER = {"15_000": "10", ">= 500": ">= 2", "% 100": "% 2"}  # steps of a long run, moved into a short one
BEGIN = DOC[: DOC.index("## 1.")]
CHAPTERS = dict(re.findall(r"^## (\d+)\. .*?\n(.*?)(?=^## |\Z)", DOC, re.DOTALL | re.MULTILINE))


def _code(text: str, on: str) -> str:
    code = "\n".join(re.findall(r"```python\n(.*?)```", text, re.DOTALL))
    for old, new in SMALLER.items():
        code = code.replace(old, new)
    if on == "gpu":
        return code
    code = code.replace('"cuda"', '"cpu"')
    return code.replace('backend="cpu"', 'backend="auto"' if on == "reference" else 'backend="cuda"')


def _data(scene: cs.Scene, gaussians: cs.Gaussians) -> None:
    """The files that the experiments open."""
    images = {view.name: view.image for view in scene if view.image is not None}
    torch.save({name: image.mean(-1, keepdim=True).expand(-1, -1, 16) for name, image in images.items()}, "features.pt")
    with torch.no_grad():
        torch.save({view.name: cs.render(gaussians, view, depth=True).depth for view in scene}, "depths.pt")
    points = {"points": scene.points, "colors": scene.point_colors}
    torch.save(
        {"viewmats": scene.viewmats, "Ks": scene.Ks, "images": torch.stack([*images.values()]), **points}, "mine.pt"
    )
    cs.save(gaussians, "scene.ply")


def _tier(backend: str, *_: object, fused: bool) -> str:
    """What `auto` stands for on a GPU."""
    return backend if backend != "auto" else "fused" if fused else "cuda"


@pytest.mark.parametrize("on", ["reference", "stand-ins", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("number", [n for n, text in CHAPTERS.items() if "```python" in text])
def test_the_experiment_runs(number: str, on: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if on == "gpu" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    runs: list[cs.Run] = []

    class Short(cs.Run):
        def __init__(self, *args: Any, **as_run: Any) -> None:
            as_run["steps"] = min(STEPS, as_run.get("steps", STEPS))
            super().__init__(*args, **as_run)
            runs.append(self)

    scene, gaussians = synthetic_scene(n_gaussians=60, n_views=9, size=16)
    monkeypatch.chdir(tmp_path)
    _data(scene, gaussians)
    monkeypatch.setattr(cs, "load_scene", lambda *_args, **_options: scene)
    monkeypatch.setattr(cs, "Run", Short)
    monkeypatch.setattr(recipe, "Run", Short)
    if on == "stand-ins":
        monkeypatch.setattr(cuda, "launch", FakeKernels())
        monkeypatch.setattr(loss, "on_kernels", lambda _image: True)
        monkeypatch.setattr(run_module, "resolve_backend", _tier)

    names: dict[str, Any] = {}
    if number not in {"1", "2", "14"}:  # those stand alone
        exec(_code(BEGIN, on), names)  # noqa: S102 - our own documentation
    exec(_code(CHAPTERS[number], on), names)  # noqa: S102
    if number == "14":
        names["flat"](scene, progress=False)
    if number == "2":
        assert Path("view.png").exists()
        return
    assert runs[-1].step == STEPS
    if on != "reference":
        named = re.search(r"Backend: `(\w+)`", CHAPTERS[number])
        assert named is not None
        assert runs[-1].backend == named[1], runs[-1].backend_reason


def test_nothing_is_replaced_in_vain() -> None:
    code = "\n".join(re.findall(r"```python\n(.*?)```", DOC, re.DOTALL))
    assert [old for old in SMALLER if old not in code] == []
    assert list(CHAPTERS) == [str(n) for n in range(1, 15)]

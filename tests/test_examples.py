"""The scripts in `examples/` run, at reduced size."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.slow
def test_custom_loss_flattens_the_gaussians(capsys: pytest.CaptureFixture[str]) -> None:
    example = _load(EXAMPLES / "custom_loss" / "flatten.py")
    runs = example.main(["--steps", "60", "--size", "24"])
    baseline, flattened = runs["baseline"], runs["with flatness"]
    assert set(baseline) == {"flatness", "psnr", "ssim"}
    assert flattened["flatness"] < 0.9 * baseline["flatness"]  # the term has an effect
    assert flattened["psnr"] > baseline["psnr"] - 1.0  # and training still fits the images
    assert "flatness" in capsys.readouterr().out

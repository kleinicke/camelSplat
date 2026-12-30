"""Tests run on the CPU, whatever the machine has, unless they are marked `gpu`."""

import pytest
import torch

from camelsplat.train import fused


@pytest.fixture(autouse=True)
def _no_gpu(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """The defaults are `"auto"`, so without this a test would take the GPU wherever there is one."""
    if request.node.get_closest_marker("gpu") is None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def exact_moments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adam's moments in 32 bits on the fused tier too, so that its single steps can be compared with PyTorch's."""
    monkeypatch.setattr(fused, "MOMENTS", torch.float32)

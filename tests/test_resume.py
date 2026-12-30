"""A run continued from a checkpoint ends in the same state as the same run done in one go.

The reference tier on the CPU is deterministic (single-threaded sums in a fixed order, every random draw from a
seeded generator the run owns), so the comparison is bit for bit: no tolerance.
"""

import copy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from camelsplat import Run, View, image_loss, strategies
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.train.dropout import Dropout
from camelsplat.train.refine import AppearanceCorrection, BilateralGrid, PoseRefinement
from camelsplat.train.run import _words
from camelsplat.train.schedule import ResolutionSchedule

STEPS = 60  # refinement rounds at 20 and 40, an opacity reset at 50: before and after the checkpoint at 30
ROUNDS: dict[str, Any] = {"start": 19, "every": 20, "stop": 1000}
CLASSIC = strategies.classic(**ROUNDS, reset_every=50, grad_threshold=1e-3)

RECIPES: dict[str, dict[str, Any]] = {
    "default": {},
    "absgrad": {"strategy": strategies.classic(**ROUNDS, reset_every=50, absgrad=True)},
    "budget": {"strategy": strategies.budget(90, **ROUNDS, reset_every=50)},
    "mcmc": {"strategy": strategies.mcmc(90, **ROUNDS, growth=0.2, min_opacity=0.2)},
    "dropout": {"dropout": 0.2},
    "mip": {"mip": True},
    "refine": {"pose_opt": PoseRefinement(start=5), "appearance": AppearanceCorrection(start=5)},
    "bilateral": {"appearance": BilateralGrid(start=5)},
    "schedule": {"resolution_schedule": 2.0, "resolution_until": 40},
}


def _run(recipe: str) -> Run:
    scene, _ = synthetic_scene(n_gaussians=60, n_views=8, size=32)
    settings: dict[str, Any] = {
        "strategy": CLASSIC,
        "steps": STEPS,
        "sh_degree": 1,
        "sh_degree_interval": 20,
        **RECIPES[recipe],
    }
    return Run(scene, **settings)


def _plain(value: object) -> object:
    """Attributes of an option that are state: tensors, numbers, generators and containers of them."""
    if isinstance(value, torch.Generator):
        return value.get_state()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (torch.Tensor, bool, int, float, str)):
        return value
    return None  # callbacks, references to other objects


def _state(run: Run) -> dict[str, Any]:
    """Everything the next step depends on."""
    opt = run.optimizer
    return {
        "step": run.step,
        "params": dict(run.gaussians.params),
        "buffers": dict(run.gaussians.buffers),  # the densification statistics, the 3D filter
        "optimizer": {g["name"]: {"lr": g["lr"], **opt.state[g["params"][0]]} for g in opt.param_groups},
        "order": list(run._order),
        "order_rng": run._order_rng.get_state(),
        "rng": run.rng.get_state(),
        "state": run.state,
        "collected": list(run._collected),
        "options": [_plain(vars(option)) for option in run._options],  # also what `state_dict` leaves out
        "listeners": len(run.gaussians.on_change),
    }


def _assert_same(a: object, b: object, where: str = "state") -> None:
    assert type(a) is type(b), where
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        assert a.dtype == b.dtype, where
        assert a.shape == b.shape, where
        assert torch.equal(a, b), where
    elif isinstance(a, dict) and isinstance(b, dict):
        assert list(a) == list(b), where
        for key, value in a.items():
            _assert_same(value, b[key], f"{where}.{key}")
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_same(x, y, f"{where}[{i}]")
    else:
        assert a == b, where


@pytest.mark.slow
@pytest.mark.parametrize("recipe", list(RECIPES))
def test_resumed_run_ends_in_the_same_state(recipe: str, tmp_path: Path) -> None:
    torch.manual_seed(123)
    global_rng = torch.get_rng_state()
    full = _run(recipe)
    start = len(full.gaussians)
    full.train()
    assert len(full.gaussians) != start  # the set changed, so the checkpoint lies between two changes

    first = _run(recipe)
    first.train(until=STEPS // 2)
    first.save(tmp_path / "half.pt")
    del first  # the resumed run gets nothing from it but the file

    resumed = _run(recipe)
    resumed.load(tmp_path / "half.pt")
    assert resumed.step == STEPS // 2
    resumed.train()

    assert resumed.step == full.step == STEPS
    _assert_same(_state(resumed), _state(full))
    # No draw comes from the global generator, so nothing outside the checkpoint decides the result.
    assert torch.equal(torch.get_rng_state(), global_rng)


def test_checkpoint_restores_the_state_it_was_written_from(tmp_path: Path) -> None:
    run = _run("mip")
    run.train(until=20)  # ends with a refinement round: the 3D filter is stale when the checkpoint is written
    run.save(tmp_path / "ckpt.pt")
    loaded = _run("mip")
    loaded.load(tmp_path / "ckpt.pt")
    _assert_same(_state(loaded), _state(run))


def test_a_checkpoint_from_the_head_of_the_loop_goes_on_with_that_view(tmp_path: Path) -> None:
    def go(run: Run, *, save: bool = False) -> list[str]:
        seen = []
        for view in run.views():
            if view.name == "001.png":  # a photo that the loop leaves out
                continue
            if save and run.step == 9:
                run.save(tmp_path / "ckpt.pt")
            seen.append(view.name)
            run.update(image_loss(run.render(view).image, view.image))
        return seen

    scene, _ = synthetic_scene(n_gaussians=20, n_views=4, size=16)
    whole, resumed = (Run(scene, strategy=None, steps=20, sh_degree=0) for _ in range(2))
    seen = go(whole, save=True)
    resumed.load(tmp_path / "ckpt.pt")
    assert go(resumed) == seen[9:]
    assert torch.equal(resumed.gaussians.params["means"], whole.gaussians.params["means"])


def test_load_refuses_another_run(tmp_path: Path) -> None:
    _run("default").save(tmp_path / "ckpt.pt")
    with pytest.raises(ValueError, match=r"its options: \['Average'\], here: \['Mip3DFilter', 'Average'\]"):
        _run("mip").load(tmp_path / "ckpt.pt")
    with pytest.raises(ValueError, match="its rules: 1, here: 0"):
        Run(synthetic_scene(size=16)[0], strategy=None).load(tmp_path / "ckpt.pt")


def test_load_refuses_photos_of_another_size(tmp_path: Path) -> None:
    Run(synthetic_scene(size=32)[0]).save(tmp_path / "ckpt.pt")
    with pytest.raises(ValueError, match=r"photos .*, the first of 32 x 32, now .*, the first of 16 x 16"):
        Run(synthetic_scene(size=16)[0]).load(tmp_path / "ckpt.pt")


def test_load_refuses_other_settings(tmp_path: Path) -> None:
    """Some would act from here on, others not at all: neither is the run that was asked for."""
    scene, _ = synthetic_scene(n_gaussians=20, n_views=4, size=16)

    def rule(run: Run) -> None:
        run.state["called"] = True

    def make(**settings: Any) -> Run:
        usual: dict[str, Any] = {"budget": 50, "steps": 8, "sh_degree": 0}
        return Run(scene, strategy=["budget", rule], **usual | settings)

    make().save(tmp_path / "ckpt.pt")
    make(cache_images=False).load(tmp_path / "ckpt.pt")
    for name, value, said in (
        ("budget", 40, r"strategy BudgetStrategy\(.*budget=50, .*rule, now .*budget=40, "),
        ("background", (1.0, 1.0, 1.0), r"background \(0, 0, 0\), now \(1, 1, 1\)"),
        ("ssim_weight", 0.5, "ssim_weight 0.2, now 0.5"),
        ("extent", 3.0, "extent .*, now 3"),
        ("seed", 1, "seed 0, now 1"),
    ):
        with pytest.raises(ValueError, match=f"other settings .*{said}"):
            make(**{name: value}).load(tmp_path / "ckpt.pt")


def _rule(run: Run, at: int) -> None:
    run.state["at"] = at


@pytest.mark.parametrize(
    ("name", "saved", "other"),
    [
        ("pose_opt", PoseRefinement(lr=1e-4), PoseRefinement(lr=1e-1)),
        ("appearance", AppearanceCorrection(), AppearanceCorrection(start=7)),
        ("appearance", BilateralGrid(), BilateralGrid(tv_weight=0)),
        ("dropout", Dropout(0.1), Dropout(0.2)),
        ("resolution_schedule", ResolutionSchedule(4.0), ResolutionSchedule(2.0)),
        ("background", torch.zeros(3), torch.ones(3)),
        ("strategy", partial(_rule, at=1), partial(_rule, at=2)),
    ],
)
def test_an_option_that_is_an_object_is_compared_too(tmp_path: Path, name: str, saved: Any, other: Any) -> None:
    """By what it was made with."""
    scene, _ = synthetic_scene(n_gaussians=20, n_views=4, size=16)

    def make(value: Any) -> Run:
        settings: dict[str, Any] = {"strategy": None, "steps": 8, "sh_degree": 0, name: value}
        return Run(scene, **settings)

    make(saved).save(tmp_path / "ckpt.pt")
    make(copy.deepcopy(saved)).load(tmp_path / "ckpt.pt")
    with pytest.raises(ValueError, match=f"other settings .*{name} .*, now "):
        make(other).load(tmp_path / "ckpt.pt")


def test_settings_have_no_addresses_and_equal_numbers_read_the_same() -> None:
    @dataclass(frozen=True)
    class Prune:
        which: Any
        every: float = 100

    def make() -> Any:
        return lambda run: run

    assert _words(Prune(make())) == _words(Prune(make(), every=100.0))
    assert " at 0x" not in _words([Prune(make()), Prune(object()), make(), {"a": object()}])
    assert _words((1, 0.5)) == _words([1.0, np.float64(0.5)]) == _words(np.array([1.0, 0.5])) == "(1, 0.5)"
    assert _words({"a": 1}) != _words({"a": 2})


def test_what_a_loss_remembers_and_learns_survives_a_checkpoint(tmp_path: Path) -> None:
    scene, _ = synthetic_scene(n_gaussians=20, n_views=4, size=16)

    def start() -> tuple[Run, torch.nn.Parameter]:
        gain = torch.nn.Parameter(torch.ones(3))
        return Run(scene, strategy=None, steps=6, sh_degree=0, learn=torch.optim.Adam([gain], lr=0.01)), gain

    def go(run: Run, gain: torch.nn.Parameter, until: int) -> None:
        def loss(run: Run, view: View) -> torch.Tensor:
            run.state["seen"] = [*run.state.get("seen", []), view.name]
            return image_loss(run.render(view).image * gain, view.image)

        run.train(loss, until=until)

    whole, gain = start()
    go(whole, gain, 6)
    first, first_gain = start()
    go(first, first_gain, 3)
    first.save(tmp_path / "ckpt.pt")
    resumed, resumed_gain = start()
    resumed.load(tmp_path / "ckpt.pt")
    go(resumed, resumed_gain, 6)
    assert not torch.equal(gain, torch.ones(3))
    assert torch.equal(resumed_gain, gain)
    assert resumed.state == whole.state
    assert len(whole.state["seen"]) == 6
    assert torch.equal(resumed.gaussians.params["means"], whole.gaussians.params["means"])

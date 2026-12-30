"""`camelsplat check`: the report on an installation."""

import os
import tomllib
from pathlib import Path

import pytest
import torch

import camelsplat as cs
from camelsplat import check as checks
from camelsplat import cli
from camelsplat.check import Finding, check, format_findings, smoke_train
from camelsplat.data.synthetic import synthetic_scene


def test_check_names_what_is_there_and_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checks.importlib.util, "find_spec", lambda name: None if name == "lpips" else object())
    findings = {f.name: f for f in check(train=False)}
    assert findings["versions"].text.startswith("camelsplat ")
    assert findings["lpips"].state == "optional"
    assert 'pip install "camelsplat[lpips]"' in findings["lpips"].text  # what is missing comes with its remedy
    assert findings["viser"].state == "ok"
    assert not any(name.startswith("train") for name in findings)


def test_each_missing_package_comes_with_the_extra_that_has_it(monkeypatch: pytest.MonkeyPatch) -> None:
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    packages: dict[str, str] = {}  # where the distribution has another name than the module
    monkeypatch.setattr(checks.importlib.util, "find_spec", lambda _: None)
    missing = [f for f in check(train=False) if '"camelsplat[' in f.text]
    assert [f.name for f in missing] == [module for module, _, _ in checks.EXTRAS]
    for finding in missing:
        extra = finding.text.split("camelsplat[")[1].split("]")[0]
        requirement = project["optional-dependencies"][extra][0]
        assert requirement.startswith(packages.get(finding.name, finding.name))


@pytest.mark.parametrize(("arch", "untested"), [((8, 0), True), ((10, 0), True), ((7, 5), False), ((12, 0), False)])
def test_kernels_that_no_card_has_tested_are_named(
    monkeypatch: pytest.MonkeyPatch, arch: tuple[int, int], *, untested: bool
) -> None:
    monkeypatch.setattr(checks._kernels, "load_module", lambda *_: None)
    monkeypatch.setattr(checks.torch.cuda, "get_device_capability", lambda: arch)
    finding = checks._kernel_library()
    assert finding.state == "ok"
    assert ("not tested on one yet" in finding.text) == untested


def test_the_short_run_learns() -> None:
    first, last, rate = smoke_train("cpu", "reference", steps=30)
    assert last < first
    assert rate > 0


@pytest.mark.mps
@pytest.mark.parametrize(("name", "count"), [("budget", [300]), ("classic", []), ("mcmc", [300])])
def test_every_strategy_trains_on_an_apple_gpu(name: str, count: list[int]) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("no MPS device")
    scene, _ = synthetic_scene()
    rule = getattr(cs.strategies, name)(*count, start=50, every=25)  # so that it acts
    trained = cs.fit(scene, strategy=rule, steps=200, device="mps", resolution_schedule=2)
    assert cs.evaluate(trained, scene)["psnr"] > 15


def test_a_tier_that_cannot_train_is_a_failure_with_its_reason() -> None:
    finding = checks._trained("train, no such tier", "cpu", "no-such-backend")
    assert finding.state == "failed"
    assert "no-such-backend" in finding.text


def test_the_report_says_what_the_machine_is_ready_for() -> None:
    fine = [Finding("viser", "ok", "1.0"), Finding("train, reference tier (cpu)", "ok", "60 steps")]
    assert "Ready for: the built-in scene" in format_findings(fine)
    assert "camelsplat train --synthetic --steps 300" in format_findings(fine)  # minutes on a CPU, not half an hour
    gpu = [*fine, Finding("train, fused tier (cuda)", "ok", "60 steps")]
    assert "training real scenes on the GPU" in format_findings(gpu)
    untried = [Finding("kernels", "ok", "for this GPU")]  # with --no-train
    assert "training real scenes on the GPU" in format_findings(untried)
    broken = [*fine, Finding("train, fused tier (cuda)", "failed", "RuntimeError: no")]
    assert "FAILED" in format_findings(broken)
    assert "Ready for" not in format_findings(broken)


def test_the_command_fails_when_something_that_should_work_does_not(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["check", "--no-train"])
    assert "versions" in capsys.readouterr().out
    monkeypatch.setattr(cli, "check", lambda train: [Finding("train", "failed", "it broke")])  # noqa: ARG005
    with pytest.raises(SystemExit) as stop:
        cli.main(["check"])
    assert stop.value.code == 1
    assert "it broke" in capsys.readouterr().out


def test_the_command_sets_the_allocator_up_unless_the_user_did(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    cli.main(["check", "--no-train"])
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
    cli.main(["check", "--no-train"])
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:64"
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "max_split_size_mb:64")
    cli.main(["check", "--no-train"])
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ

"""Kernel loader tests that need no GPU and no network."""

from __future__ import annotations

import hashlib
import importlib.util
import struct
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from camelsplat import _kernels as k

BINARY = b"not really a cubin"


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ((8, 9), "sm_89"),  # exact
        ((8, 6), "sm_86"),
        ((8, 7), "sm_86"),  # lower, same major
        ((9, 0), "sm_90"),
        ((10, 3), "compute_80"),  # other major: PTX
        ((7, 5), None),  # older than everything
        ((12, 0), "compute_80"),
    ],
)
def test_select_target(arch: tuple[int, int], expected: str | None) -> None:
    assert k.select_target(["sm_80", "sm_86", "sm_89", "sm_90", "compute_80"], arch) == expected


def test_select_target_prefers_highest_lower_sass_and_ptx() -> None:
    assert k.select_target(["sm_80", "sm_86", "compute_75", "compute_80"], (8, 9)) == "sm_86"
    assert k.select_target(["compute_70", "compute_80", "compute_90"], (8, 9)) == "compute_80"
    assert k.select_target(["sm_80"], (9, 0)) is None  # SASS of another major never runs
    assert k.select_target([], (8, 0)) is None


@pytest.mark.parametrize("arch", [(7, 5), (8, 6), (8, 9), (12, 0)])  # RTX 20, 30, 40, 50
def test_every_rtx_generation_has_machine_code(arch: tuple[int, int]) -> None:
    targets = tomllib.loads((k.KERNELS_DIR / "splat" / "build.toml").read_text())["targets"]
    assert k.select_target(targets, arch) == "sm_{}{}".format(*arch)


def test_pack_args() -> None:
    t = torch.zeros(4)
    buf = k.pack_args("pilfip", (t, 7, -(2**40), 0.5, 3, None))
    assert buf == struct.pack("@PiqfiP", t.data_ptr(), 7, -(2**40), 0.5, 3, 0)
    assert len(buf) == 8 + 8 + 8 + 4 + 4 + 8  # the int32 after the pointer is padded to the int64's alignment


def test_pack_args_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="takes 2 arguments"):
        k.pack_args("pi", (1,))
    with pytest.raises(ValueError, match="unknown signature letter"):
        k.pack_args("x", (1,))


def test_a_tensor_on_the_cpu_does_not_reach_a_kernel() -> None:
    kernel: Any = SimpleNamespace(name="cs_test", signature="pi", module=SimpleNamespace(device="cuda:0"))
    with pytest.raises(
        ValueError, match="cs_test: a tensor is on the CPU; photos, cameras and Gaussians must be on cuda:0"
    ):
        k.launch(kernel, (1, 1, 1), (1, 1, 1), (torch.zeros(3), 3))


def write_library(root: Path, binary: bytes = BINARY, sha: str | None = None) -> Path:
    lib = root / "lib"
    lib.mkdir()
    sha = sha or hashlib.sha256(binary).hexdigest()
    (lib / "manifest.toml").write_text(
        f"""name = "lib"
build_id = "0123456789ab"
toolkit = "12.8"
kind = "cubin"

[files]
sm_80 = {{ name = "lib-0123456789ab-sm_80.fatbin", sha256 = "{sha}", size = {len(binary)} }}
compute_80 = {{ name = "lib-0123456789ab-compute_80.fatbin", sha256 = "{sha}", size = {len(binary)} }}
"""
    )
    return lib / "manifest.toml"


def test_read_manifest(tmp_path: Path) -> None:
    m = k.read_manifest(write_library(tmp_path))
    assert (m.name, m.build_id, m.toolkit) == ("lib", "0123456789ab", (12, 8))
    assert set(m.files) == {"sm_80", "compute_80"}
    assert m.files["sm_80"].name == "lib-0123456789ab-sm_80.fatbin"
    assert m.files["sm_80"].size == len(BINARY)


def test_malformed_manifest_raises(tmp_path: Path) -> None:
    path = write_library(tmp_path)
    path.write_text('name = "lib"\n')
    with pytest.raises(k.KernelUnavailableError, match="malformed"):
        k.read_manifest(path)


def test_missing_manifest_raises(tmp_path: Path) -> None:
    with pytest.raises(k.KernelUnavailableError, match="not built yet"):
        k.load_module("nope", "cpu", root=tmp_path)
    with pytest.raises(k.KernelUnavailableError, match="not built yet"):
        k.read_manifest(tmp_path / "x" / "manifest.toml")


def test_locate_in_a_folder_of_your_own_then_in_the_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = k.read_manifest(write_library(tmp_path)).files["sm_80"]
    monkeypatch.setattr(k, "KERNELS_DIR", tmp_path)
    monkeypatch.setenv(k.KERNEL_PATH_ENV, str(tmp_path / "bin"))
    package, own = tmp_path / "lib" / spec.name, tmp_path / "bin" / "lib" / spec.name
    own.parent.mkdir(parents=True)
    own.write_bytes(BINARY)
    assert k.locate(spec, "lib") == BINARY
    own.write_bytes(b"tampered binary!!!!"[: len(BINARY)])  # same size, other bytes: never loaded
    package.write_bytes(BINARY)
    assert k.locate(spec, "lib") == BINARY
    package.write_bytes(BINARY[:-1])
    with pytest.raises(k.KernelUnavailableError, match="missing from the package or damaged: install camelSplat again"):
        k.locate(spec, "lib")


def test_error_message_and_pickle() -> None:
    import pickle  # noqa: PLC0415

    e = k.KernelUnavailableError("lib", "no binary for sm_75")
    assert "'lib'" in str(e)
    assert pickle.loads(pickle.dumps(e)).reason == "no binary for sm_75"  # noqa: S301


def test_cpu_device_raises_with_context(tmp_path: Path) -> None:
    write_library(tmp_path)
    with pytest.raises(k.KernelUnavailableError, match="NVIDIA CUDA device"):
        k.load_module("lib", "cpu", root=tmp_path)


@pytest.mark.parametrize(
    ("platform", "built", "driver", "want"),
    [
        ("darwin", None, None, "a Mac does not have"),
        ("win32", None, None, "built without CUDA, as `pip install torch` gives it on Windows: install a CUDA build"),
        ("linux", None, None, "built without CUDA: install a CUDA build"),
        ("linux", "13.0", None, "no NVIDIA driver was found"),
        ("linux", "13.0", (12, 8), "supports CUDA 12.8 and this PyTorch was built for 13.0: update the driver to vers"),
        ("linux", "12.8", (12, 4), "check CUDA_VISIBLE_DEVICES"),  # an older driver of the same major version works
    ],
)  # fmt: skip
def test_why_there_is_no_gpu(
    monkeypatch: pytest.MonkeyPatch, platform: str, built: str | None, driver: tuple[int, int] | None, want: str
) -> None:
    def version() -> tuple[int, int]:
        if driver is None:
            msg = "libcuda.so.1: cannot open shared object file"
            raise OSError(msg)
        return driver

    monkeypatch.setattr(k.sys, "platform", platform)
    monkeypatch.setattr(torch.version, "cuda", built)
    monkeypatch.setattr(k, "driver_version", version)
    reason = k.no_cuda_reason()
    assert want in reason
    assert "\n" not in reason


def test_a_driver_too_old_for_the_kernels_names_the_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_library(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(k, "driver_version", lambda: (12, 4))
    with pytest.raises(
        k.KernelUnavailableError, match=r"supports CUDA 12\.4 and the kernels need 12\.8.* 570 or newer"
    ):
        k.load_module("lib", "cuda:0", root=tmp_path)


def test_a_gpu_older_than_the_kernels_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_library(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (6, 1))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "GeForce GTX 1080")
    monkeypatch.setattr(k, "driver_version", lambda: (13, 0))
    with pytest.raises(k.KernelUnavailableError, match=r"no kernels for this GPU \(GeForce GTX 1080.* RTX 20"):
        k.load_module("lib", "cuda:0", root=tmp_path)


def test_committed_manifest_matches_the_sources() -> None:
    """The kernels were built from the sources in the repository, for every target."""
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("build_kernels", root / "tools" / "build_kernels.py")
    assert spec is not None
    assert spec.loader is not None
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    for config in k.KERNELS_DIR.glob("*/build.toml"):
        path = config.with_name("manifest.toml")
        written = tomllib.loads(path.read_text())
        assert written["sources"] == build.source_hash(path.parent), "sources changed: rebuild the kernels"
        assert list(written["files"]) == tomllib.loads(config.read_text())["targets"]
        manifest = k.read_manifest(path)
        assert all(manifest.build_id in f.name for f in manifest.files.values())

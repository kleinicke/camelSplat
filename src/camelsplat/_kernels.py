"""Prebuilt CUDA kernels: per-arch binaries, checked by hash and loaded through the CUDA driver API.

Adapted from fastforks' `_core/kernels.py` (our own code).

A kernel library lives in `camelsplat/kernels/<library>/`: the CUDA sources, `build.toml` (how to build) and
`manifest.toml` (written by `tools/build_kernels.py`: build id, toolkit, one binary per target with SHA-256).
In a release the binaries lie next to the manifest; `CAMELSPLAT_KERNEL_PATH` names folders that are searched first, for
kernels you built yourself. Every binary is hashed against the manifest and loaded from the hashed bytes.

Target selection for a GPU of compute capability `X.Y` (see `select_target`): `sm_XY`, else the highest `sm_XZ`
with `Z < Y` (same major: binary compatible), else the highest `compute_N` PTX with `N <= XY` (JIT-compiled by the
driver), else `KernelUnavailableError`. Nothing ever falls back to another backend.

Usage:
    module = load_module("rasterize", torch.device("cuda"))
    kernel = module.function("rasterize_fwd", "pplif")  # p: pointer, i: int32, l: int64, f: float32
    grid, block = linear(n)
    launch(kernel, grid, block, (means, out, n, 3, 0.5), smem=0)
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import logging
import os
import re
import struct
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

log = logging.getLogger(__name__)

KERNEL_PATH_ENV = "CAMELSPLAT_KERNEL_PATH"
KERNELS_DIR = Path(__file__).parent / "kernels"
_TARGET = re.compile(r"(sm|compute)_(\d+)")
# Linux driver branch that first supports a CUDA toolkit (for the remedy in the error).
_MIN_DRIVER = {(12, 8): 570, (12, 9): 575, (13, 0): 580, (13, 1): 590}
# p: pointer (tensor, int address or None), i: int32, l: int64, f: float32
_STRUCT = {"p": "P", "i": "i", "l": "q", "f": "f"}
_SMEM_DEFAULT = 48 * 1024


class KernelUnavailableError(RuntimeError):
    """A kernel library cannot be loaded on this machine; there is no fallback to another backend.

    Attributes:
        library: Kernel library name, e.g. `"rasterize"`.
        reason: Why it cannot be loaded, with the remedy.
    """

    def __init__(self, library: str, reason: str) -> None:
        """Create the error.

        Args:
            library: Kernel library name.
            reason: Human-readable cause, ideally with a remedy.
        """
        super().__init__(f"kernel library {library!r} unavailable: {reason}")
        self.library = library
        self.reason = reason

    def __reduce__(self) -> tuple[type, tuple[str, str]]:
        """Pickle with both arguments (the default would pass the formatted message only)."""
        return type(self), (self.library, self.reason)


@dataclass(frozen=True)
class FileSpec:
    """A binary of the manifest.

    Attributes:
        name: File name, e.g. `"rasterize-0123456789ab-sm_89.fatbin"`.
        sha256: Lower-case hex SHA-256 of the file.
        size: Size in bytes.
    """

    name: str
    sha256: str
    size: int


@dataclass(frozen=True)
class KernelManifest:
    """Binaries of one kernel library build.

    Attributes:
        name: Library name, e.g. `"rasterize"`.
        build_id: Hash of sources + build settings + toolkit; part of every file name.
        toolkit: CUDA toolkit `(major, minor)` the binaries were built with (the driver must support it).
        files: Binary per target (`"sm_86"`, `"compute_80"`, ...).
    """

    name: str
    build_id: str
    toolkit: tuple[int, int]
    files: Mapping[str, FileSpec]


def read_manifest(path: Path) -> KernelManifest:
    """Read a `manifest.toml`.

    Raises:
        KernelUnavailableError: The file is missing (library not built yet) or malformed.
    """
    library = path.parent.name
    if not path.is_file():
        msg = f"no {path} (not built yet: run `uv run python tools/build_kernels.py {library}` on a machine with nvcc)"
        raise KernelUnavailableError(library, msg)
    with path.open("rb") as f:
        d = tomllib.load(f)
    try:
        major, minor = (int(v) for v in d["toolkit"].split("."))
        files = {target: FileSpec(f["name"], f["sha256"], int(f["size"])) for target, f in d["files"].items()}
        if d["kind"] != "cubin" or not files or not all(_TARGET.fullmatch(t) for t in files):
            raise ValueError(d["kind"])  # noqa: TRY301 - reported as KernelUnavailableError below
        return KernelManifest(d["name"], d["build_id"], (major, minor), files)
    except (KeyError, ValueError, TypeError, AttributeError) as e:
        raise KernelUnavailableError(library, f"{path}: malformed kernel manifest ({e!r})") from e


def select_target(targets: Iterable[str], arch: tuple[int, int]) -> str | None:
    """Pick the binary for compute capability `arch` (rules in the module docstring); `None` if none fits."""
    sm = arch[0] * 10 + arch[1]
    sass: dict[int, str] = {}
    ptx: dict[int, str] = {}
    for t in targets:
        m = _TARGET.fullmatch(t)
        if m:
            (sass if m[1] == "sm" else ptx)[int(m[2])] = t
    if sm in sass:
        return sass[sm]
    same_major = [n for n in sass if n // 10 == arch[0] and n < sm]
    if same_major:
        return sass[max(same_major)]
    older_ptx = [n for n in ptx if n <= sm]
    return ptx[max(older_ptx)] if older_ptx else None


def pack_args(signature: str, args: Sequence[torch.Tensor | float | None]) -> bytes:
    """Pack `args` into the kernel parameter buffer described by `signature` (tensors become data pointers).

    Raises:
        ValueError: The number of arguments differs from the signature's, or the signature has an unknown letter.
    """
    if len(args) != len(signature):
        msg = f"signature {signature!r} takes {len(signature)} arguments, got {len(args)}"
        raise ValueError(msg)
    vals = [
        (a.data_ptr() if isinstance(a, torch.Tensor) else int(a or 0)) if c == "p" else a
        for c, a in zip(signature, args, strict=True)
    ]
    try:
        return struct.pack("@" + "".join(_STRUCT[c] for c in signature), *vals)
    except KeyError as e:
        msg = f"unknown signature letter {e.args[0]!r} in {signature!r} (use p, i, l, f)"
        raise ValueError(msg) from e


# ------------------------------------------------------------------------------------- locate and verify


def search_path() -> list[Path]:
    """The directories of `CAMELSPLAT_KERNEL_PATH` (`os.pathsep`-separated, `~` expanded)."""
    return [Path(p).expanduser().absolute() for p in os.environ.get(KERNEL_PATH_ENV, "").split(os.pathsep) if p]


def _matches(data: bytes, spec: FileSpec) -> bool:
    return len(data) == spec.size and hashlib.sha256(data).hexdigest() == spec.sha256


def locate(spec: FileSpec, library: str) -> bytes:
    """Return the verified bytes of `spec`, from a folder of `CAMELSPLAT_KERNEL_PATH` or from the package.

    Each folder is tried as `<folder>/<library>/<name>` and `<folder>/<name>`. A file that does not match the manifest
    is skipped with a warning.

    Raises:
        KernelUnavailableError: No such file, or none that matches.
    """
    candidates = [p for d in search_path() for p in (d / library / spec.name, d / spec.name)]
    for path in [*candidates, KERNELS_DIR / library / spec.name]:
        if path.is_file():
            data = path.read_bytes()
            if _matches(data, spec):
                return data
            log.warning("not using %s: it does not match its manifest (size or SHA-256)", path)
    msg = (
        f"{spec.name} is missing from the package or damaged: install camelSplat again, or build the kernels and set "
        f"{KERNEL_PATH_ENV} to their folder (CONTRIBUTING.md)"
    )
    raise KernelUnavailableError(library, msg)


# --------------------------------------------------------------------------------------- driver API


@functools.cache
def _libcuda() -> ctypes.CDLL:
    lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    lib.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        *[ctypes.c_uint] * 7,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    return lib


def _error_name(res: int) -> str:
    name = ctypes.c_char_p()
    if _libcuda().cuGetErrorName(res, ctypes.byref(name)) != 0 or name.value is None:
        return f"CUDA driver error {res}"
    return f"{name.value.decode()} ({res})"


def _check(res: int, what: str) -> None:
    """Raise on a failed driver call at run time (a launch failure is a bug or a sticky CUDA error)."""
    if res != 0:
        msg = f"{_error_name(res)} in {what}"
        raise RuntimeError(msg)


def driver_version() -> tuple[int, int]:
    """CUDA version supported by the installed driver, e.g. `(13, 0)`."""
    v = ctypes.c_int()
    _check(_libcuda().cuDriverGetVersion(ctypes.byref(v)), "cuDriverGetVersion")
    return v.value // 1000, v.value % 1000 // 10


def no_cuda_reason() -> str:
    """Why PyTorch sees no NVIDIA GPU here and what to do about it, in one sentence without a full stop."""
    built = torch.version.cuda
    if sys.platform == "darwin":
        return "the CUDA kernels need an NVIDIA GPU, which a Mac does not have"
    if built is None:
        why = ", as `pip install torch` gives it on Windows" if sys.platform == "win32" else ""
        return (
            f"this PyTorch ({torch.__version__}) was built without CUDA{why}: "
            "install a CUDA build (https://pytorch.org/get-started/locally)"
        )
    try:
        driver = driver_version()
    except (OSError, RuntimeError):
        return "no NVIDIA driver was found: this machine has no NVIDIA GPU, or its driver is not installed"
    if driver[0] < int(built.split(".")[0]):  # within one major version older drivers run newer builds
        need = 580 if built.startswith("13") else _MIN_DRIVER[12, 8]
        return (
            f"the NVIDIA driver is too old, it supports CUDA {driver[0]}.{driver[1]} and this PyTorch was built for "
            f"{built}: update the driver to version {need} or newer"
        )
    return "the NVIDIA driver works, but PyTorch sees no GPU: check CUDA_VISIBLE_DEVICES and `nvidia-smi`"


def _context(device: torch.device) -> str:
    """`GPU sm_XY, driver CUDA a.b, torch CUDA c.d` for error messages, whatever is available."""
    try:
        arch = "sm_{}{}".format(*torch.cuda.get_device_capability(device))
    except (RuntimeError, AssertionError, ValueError):
        arch = "no GPU"
    try:
        drv = "{}.{}".format(*driver_version())
    except OSError:
        drv = "none"
    return f"GPU {arch}, driver CUDA {drv}, torch CUDA {torch.version.cuda}"


def _check_load(res: int, what: str, library: str, device: torch.device) -> None:
    if res != 0:
        raise KernelUnavailableError(library, f"{_error_name(res)} in {what} ({_context(device)})")


def cuda_device(device: torch.device | str) -> torch.device:
    """`device` with an explicit index (`cuda` -> `cuda:<current>`), so caches name one GPU."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _binary(manifest: KernelManifest, device: torch.device) -> tuple[bytes, str]:
    """The verified bytes of `manifest`'s binary for `device`, and its target.

    Raises:
        KernelUnavailableError: Not a CUDA device or no usable NVIDIA driver, driver older than the toolkit, no
            binary for this arch, or the binary is missing.
    """
    name = manifest.name
    if device.type != "cuda" or torch.version.hip or not torch.cuda.is_available():
        why = "ROCm/HIP" if torch.version.hip else f"device {device}, CUDA available: {torch.cuda.is_available()}"
        raise KernelUnavailableError(name, f"needs an NVIDIA CUDA device ({why}; {_context(device)})")
    try:
        drv = driver_version()
    except OSError as e:
        raise KernelUnavailableError(name, f"cannot load the NVIDIA driver library ({e})") from e
    if drv < manifest.toolkit:
        need = _MIN_DRIVER.get(manifest.toolkit)
        remedy = f"update the driver to version {need} or newer" if need else "update the driver"
        msg = (
            f"the NVIDIA driver is too old, it supports CUDA {drv[0]}.{drv[1]} and the kernels need "
            f"{manifest.toolkit[0]}.{manifest.toolkit[1]}: {remedy}"
        )
        raise KernelUnavailableError(name, msg)
    arch = torch.cuda.get_device_capability(device)
    target = select_target(manifest.files, arch)
    if target is None:
        have = ", ".join(sorted(manifest.files))
        msg = (
            f"there are no kernels for this GPU ({torch.cuda.get_device_name(device)}, sm_{arch[0]}{arch[1]}): "
            f"they are built for GTX 16, RTX 20 and newer ({have})"
        )
        raise KernelUnavailableError(name, msg)
    if target.startswith("compute_"):
        log.warning("%s: no SASS for sm_%d%d, JIT-compiling %s PTX (slow first load)", name, *arch, target)
    return locate(manifest.files[target], name), target


@dataclass(frozen=True)
class Kernel:
    """A function of a loaded module with its argument signature.

    Attributes:
        name: Kernel name.
        signature: One letter per argument (`p`, `i`, `l`, `f`).
        handle: The `CUfunction`.
        module: The module it belongs to (opts into large shared memory at launch).
    """

    name: str
    signature: str
    handle: ctypes.c_void_p
    module: KernelModule


class KernelModule:
    """A cubin / PTX module loaded into the primary context of one device.

    Attributes:
        tag: `name@build_id:target`, to record in results.
        device: The device whose context holds the module; launch with that device current.
    """

    def __init__(self, manifest: KernelManifest, device: torch.device) -> None:
        """Load the module.

        Args:
            manifest: The library's manifest.
            device: CUDA device with an index.

        Raises:
            KernelUnavailableError: See `_binary`; or the driver rejects the binary.
        """
        image, target = _binary(manifest, device)
        self.name = manifest.name
        self.tag = f"{manifest.name}@{manifest.build_id}:{target}"
        self.device = device
        self._image = image  # the driver may keep pointers into the image
        self._smem: dict[str, int] = {}
        with torch.cuda.device(device):
            torch.zeros(1, device=device)  # make torch's primary context current
            self._module = ctypes.c_void_p()
            res = _libcuda().cuModuleLoadData(ctypes.byref(self._module), self._image)
            _check_load(res, f"cuModuleLoadData {manifest.files[target].name}", self.name, device)

    def function(self, name: str, signature: str) -> Kernel:
        """Look up the `extern "C"` kernel `name`; `signature` has one letter per argument (`p`, `i`, `l`, `f`)."""
        if not set(signature) <= set(_STRUCT):
            msg = f"unknown signature letter in {signature!r} (use p, i, l, f)"
            raise ValueError(msg)
        handle = ctypes.c_void_p()
        res = _libcuda().cuModuleGetFunction(ctypes.byref(handle), self._module, name.encode())
        _check_load(res, f"cuModuleGetFunction {name}", self.name, self.device)
        return Kernel(name, signature, handle, self)

    def allow_smem(self, kernel: Kernel, smem: int) -> None:
        """Let `kernel` use `smem` bytes of dynamic shared memory (> 48 KB needs an opt-in; done once per size)."""
        if smem > _SMEM_DEFAULT and self._smem.get(kernel.name, 0) < smem:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            res = _libcuda().cuFuncSetAttribute(kernel.handle, 8, ctypes.c_int(smem))
            _check(res, f"cuFuncSetAttribute {kernel.name}")
            self._smem[kernel.name] = smem


_MODULES: dict[tuple[str, torch.device], KernelModule] = {}


def load_module(library: str, device: torch.device | str = "cuda", *, root: Path = KERNELS_DIR) -> KernelModule:
    """Load kernel library `library` on `device` (once per device; later calls return the same module).

    Args:
        library: Directory name below `camelsplat/kernels/`.
        device: A CUDA device.
        root: Directory holding the library directories (tests only).

    Raises:
        KernelUnavailableError: The library is not built, or has no usable binary for this GPU / driver (the message
            names the GPU arch, driver CUDA, torch CUDA and the remedy).
    """
    device = cuda_device(device)
    key = (library, device)
    if key not in _MODULES:
        _MODULES[key] = KernelModule(read_manifest(root / library / "manifest.toml"), device)
    return _MODULES[key]


def launch(
    kernel: Kernel,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: Sequence[torch.Tensor | float | None],
    smem: int = 0,
) -> None:
    """Launch `kernel` on torch's current stream and context, args packed by its signature (~3 us).

    Tensors must be contiguous CUDA tensors of the current device; the call does not synchronise. Dynamic shared
    memory above 48 KB is opted into automatically (once per size).

    Raises:
        ValueError: A tensor is on the CPU. The kernel would read its address, which crashes on most machines.
    """
    if any(isinstance(a, torch.Tensor) and not a.is_cuda for a in args):
        msg = f"{kernel.name}: a tensor is on the CPU; photos, cameras and Gaussians must be on {kernel.module.device}"
        raise ValueError(msg)
    kernel.module.allow_smem(kernel, smem)
    buf = pack_args(kernel.signature, args)
    size = ctypes.c_size_t(len(buf))
    # CU_LAUNCH_PARAM_BUFFER_POINTER, buf, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.cast(ctypes.c_char_p(buf), ctypes.c_void_p).value, 2, ctypes.addressof(size), 0
    )
    stream = torch.cuda.current_stream().cuda_stream
    res = _libcuda().cuLaunchKernel(kernel.handle, *grid, *block, smem, stream, None, extra)
    _check(res, f"launch {kernel.name}")


def linear(n: int, threads: int = 256) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """1-D launch for `n` grid-stride work items: `threads` per block, at most 65535 * 8 blocks."""
    return (min(max((n + threads - 1) // threads, 1), 65535 * 8), 1, 1), (threads, 1, 1)

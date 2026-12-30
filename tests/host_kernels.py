"""The real kernels without a GPU: `splat.cu` compiled with g++ over `cuda_on_cpu.h`, launched like on the device.

`HostKernels()` replaces `cuda.launch`; tensors stay on the CPU. It runs the sources of the kernels, not a copy of
their maths, so the values and gradients of a new kernel can be compared with the reference tier before a GPU sees
it. What this cannot show (compiler, fast maths, registers, true concurrency, speed) is listed in `cuda_on_cpu.h`.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from camelsplat import _kernels
from camelsplat.ops import cuda

if TYPE_CHECKING:
    import torch

HERE = Path(__file__).resolve().parent
SOURCES = _kernels.KERNELS_DIR / "splat"
GLM = SOURCES / "third_party" / "glm"
BUILD = HERE.parent / "build" / "host-kernels"
FORWARDED = ("cooperative_groups.h", "cooperative_groups/reduce.h", "cuda/std/limits", "cuda/std/type_traits")
TYPES = {"p": "host::Pointer", "i": "int", "l": "long long", "f": "float"}


def _launchers() -> str:
    """C++ that unpacks the parameter buffer of `_kernels.pack_args` for each kernel and launches it."""
    out = []
    for name in (name for name, library in cuda.libraries().items() if library == "splat"):
        letters = cuda.signature(name)
        fields = " ".join(f"{TYPES[c]} a{i};" for i, c in enumerate(letters))
        values = ", ".join(f"a->a{i}" for i in range(len(letters)))
        out += [
            f"struct Args_{name} {{ {fields} }};",
            f"static void body_{name}(void *p) {{ auto *a = static_cast<Args_{name} *>(p); {name}({values}); }}",
            f'extern "C" __global__ void host_{name}(void *p, int gx, int gy, int x, int y, int smem, int back) {{',
            f"    host::launch(body_{name}, p, gx, gy, x, y, smem, back != 0);\n}}",
        ]
    return "\n".join(out)


@functools.cache
def library() -> ctypes.CDLL:
    """The kernels as a shared library, built once per state of the sources (about half a minute)."""
    compiler = shutil.which("g++")
    if compiler is None or not (GLM / "glm" / "glm.hpp").is_file():
        pytest.skip("needs g++ and glm (fetch it as build.toml says) to run the kernels on the CPU")
    main = f'#include "cuda_on_cpu.h"\n#include "splat.cu"\n{_launchers()}\n'
    files = [HERE / "cuda_on_cpu.h", *sorted(p for p in SOURCES.iterdir() if p.suffix in {".cu", ".cuh", ".h"})]
    digest = hashlib.sha256(main.encode() + b"".join(p.read_bytes() for p in files)).hexdigest()[:12]
    folder = BUILD / digest
    target = folder / "splat.so"
    if not target.is_file():
        for name in FORWARDED:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text('#include "cuda_on_cpu.h"\n')
        (folder / "main.cpp").write_text(main)
        flags = ["-std=c++20", "-O1", "-w", "-fPIC", "-shared", "-U_FORTIFY_SOURCE", "-fno-stack-protector"]
        flags += ["-fno-extern-tls-init"]  # else an `extern __shared__` array calls an init function nobody defines
        includes = [f"-I{d}" for d in (folder, HERE, SOURCES, GLM)]
        part = target.with_suffix(".part")
        command = [compiler, *flags, *includes, "-o", str(part), str(folder / "main.cpp")]
        subprocess.run(command, check=True)  # noqa: S603 - the compiler on our own sources
        part.replace(target)
    return ctypes.CDLL(str(target))


class HostKernels:
    """Replaces `cuda.launch`. `launched` records the kernel names.

    Attributes:
        backwards: Run the threads of every block from the last to the first.
    """

    def __init__(self, *, backwards: bool = False) -> None:
        self.backwards = backwards
        self.launched: list[str] = []
        self._library = library()

    def __call__(
        self,
        name: str,
        device: torch.device,
        grid: int | tuple[int, int],
        threads: int | tuple[int, int],
        args: tuple,
        smem: int = 0,
    ) -> None:
        assert device.type == "cpu"
        gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
        tx, ty = threads if isinstance(threads, tuple) else (threads, 1)
        packed = _kernels.pack_args(cuda.signature(name), args)
        getattr(self._library, f"host_{name}")(packed, gx, gy, tx, ty, smem, int(self.backwards))
        self.launched.append(name)

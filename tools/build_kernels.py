"""Build kernel-library binaries (one fatbin per target) and write their `manifest.toml`.

    uv run python tools/build_kernels.py LIB [LIB ...] [--targets sm_89,compute_80] [--jobs N] [--cuda-home DIR]
        [--ccbin GCC] [--out DIR]

Adapted from fastforks' `tools/build_kernels.py` (our own code), cubin/fatbin libraries only. Reads
`src/camelsplat/kernels/<lib>/build.toml`, runs `nvcc` once per target, writes `<lib>-<build_id>-<target>.fatbin`
to `build/kernels/<lib>/` (point `CAMELSPLAT_KERNEL_PATH` at `build/kernels` to use them) and `manifest.toml` next to
the sources. In a release the binaries lie next to the manifest, and so in the package.

`build.toml` fields: `sources` (list of .cu files), `targets` (`sm_XY` SASS and `compute_N` PTX), `flags` (nvcc
flags), optional `include` (extra include dirs, relative to the library dir; their headers are part of the build
id), optional `kind` (only `"cubin"`), optional `licence`. `--targets` builds a subset (a quick loop on one GPU)
and then lists only those in the manifest: do not commit that manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBS = ROOT / "src" / "camelsplat" / "kernels"
# Bump when the nvcc command line changes: it is part of the build id, so other flags give other ids.
RECIPE = "2"
HEADERS = {".h", ".hpp", ".hh", ".inl", ".cuh", ".cu"}
TARGET = re.compile(r"(sm|compute)_(\d+)")


def find_nvcc(cuda_home: Path | None) -> Path:
    """`<cuda_home>/bin/nvcc`, else `$CUDA_HOME/bin/nvcc`, else `nvcc` on the PATH."""
    home = cuda_home or (Path(os.environ["CUDA_HOME"]) if "CUDA_HOME" in os.environ else None)
    nvcc = home / "bin" / "nvcc" if home else shutil.which("nvcc")
    if not nvcc or not Path(nvcc).is_file():
        sys.exit("nvcc not found: install the CUDA toolkit, set CUDA_HOME or pass --cuda-home")
    return Path(nvcc).absolute()


def toolkit(nvcc: Path) -> tuple[str, str]:
    """(`major.minor`, full build line) of `nvcc`."""
    out = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout  # noqa: S603 - our toolkit
    m = re.search(r"release (\d+\.\d+)", out)
    if m is None:
        sys.exit(f"cannot parse nvcc version:\n{out}")
    return m[1], out.strip().splitlines()[-1]


def gencode(target: str) -> str:
    kind, num = target.split("_")
    return f"-gencode=arch=compute_{num},code={kind}_{num}"


def include_dirs(lib_dir: Path, cfg: dict) -> list[Path]:
    """The `include` dirs of `build.toml`, resolved against the library dir."""
    return [(lib_dir / d).resolve() for d in cfg.get("include", [])]


def input_files(lib_dir: Path, cfg: dict) -> list[Path]:
    """Sources and every header / source below the library dir or an include dir, sorted (the build id's input)."""
    roots = {lib_dir.resolve(), *include_dirs(lib_dir, cfg)}
    found = {p for r in roots for p in r.rglob("*") if p.suffix in HEADERS and p.is_file()}
    found |= {(lib_dir / s).resolve() for s in cfg["sources"]}
    return sorted(found)


def source_hash(lib_dir: Path) -> str:
    """Hash of the library's own sources and `build.toml` (no toolkit, no fetched headers).

    It is written to the manifest, so a test without nvcc can tell that the sources changed after the last build.
    """
    own = [p for p in lib_dir.rglob("*") if p.suffix in HEADERS and "third_party" not in p.relative_to(lib_dir).parts]
    h = hashlib.sha256()
    for p in sorted([*own, lib_dir / "build.toml"]):
        h.update(p.relative_to(lib_dir).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def build_id(lib_dir: Path, cfg: dict, tk: str, toolchain: dict[str, str]) -> str:
    """Hash of build.toml, all source and header bytes, toolkit, recipe and toolchain."""
    h = hashlib.sha256((lib_dir / "build.toml").read_bytes() + tk.encode() + RECIPE.encode())
    h.update(repr(sorted(toolchain.items())).encode())
    for p in input_files(lib_dir, cfg):
        h.update(os.path.relpath(p, lib_dir.resolve()).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def nvcc_cmd(nvcc: Path, cfg: dict, target: str, out: Path, ccbin: str | None) -> list[str]:
    """The command, for the library folder as working directory.

    Sources and include folders are named from there: an `assert` puts the path of its file into the binary, and that
    must not say where on whose machine it was built.
    """
    cmd = [str(nvcc), *([f"-ccbin={ccbin}"] if ccbin else []), *cfg["flags"], gencode(target), "-fatbin"]
    cmd += [f"-I{d}" for d in cfg.get("include", [])]
    return [*cmd, "-o", str(out), *cfg["sources"]]


def read_config(lib_dir: Path, subset: list[str] | None) -> tuple[dict, list[str]]:
    """Parse and validate `build.toml`; the targets to build (all, or `subset`)."""
    cfg = tomllib.loads((lib_dir / "build.toml").read_text())
    if cfg.get("kind", "cubin") != "cubin":
        sys.exit(f'{lib_dir.name}: only kind = "cubin" is supported')
    for key in ("sources", "targets", "flags"):
        if key not in cfg:
            sys.exit(f"{lib_dir.name}/build.toml: missing {key!r}")
    bad = [t for t in cfg["targets"] if not TARGET.fullmatch(t)]
    if bad:
        sys.exit(f"{lib_dir.name}/build.toml: bad targets {bad} (use sm_XY or compute_N)")
    targets = cfg["targets"] if subset is None else subset
    unknown = [t for t in targets if t not in cfg["targets"]]
    if unknown:
        sys.exit(f"{lib_dir.name}: --targets {unknown} not in build.toml targets {cfg['targets']}")
    return cfg, targets


def manifest_text(
    lib_dir: Path, bid: str, tk: str, cfg: dict, toolchain: dict[str, str], files: dict[str, Path]
) -> str:
    """The manifest of one build: its binaries with their hashes, and what they were built from."""
    lines = [
        "# Generated by tools/build_kernels.py from build.toml and the sources; do not edit.",
        f'name = "{lib_dir.name}"',
        f'build_id = "{bid}"',
        f'sources = "{source_hash(lib_dir)}"',
        f'toolkit = "{tk}"',
        'kind = "cubin"',
        f"licence = {json.dumps(cfg.get('licence', 'unknown'))}",
        "",
        "[toolchain]",
        *(f"{k} = {json.dumps(v)}" for k, v in toolchain.items()),
        "",
        "[files]",
    ]
    for t, p in files.items():
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f'{t} = {{ name = "{p.name}", sha256 = "{digest}", size = {p.stat().st_size} }}')
    return "\n".join(lines) + "\n"


def build_lib(name: str, nvcc: Path, jobs: int, ccbin: str | None, out_root: Path, subset: list[str] | None) -> None:
    lib_dir = LIBS / name
    if not (lib_dir / "build.toml").is_file():
        sys.exit(f"no {lib_dir / 'build.toml'}")
    cfg, targets = read_config(lib_dir, subset)
    tk, nvcc_build = toolkit(nvcc)
    toolchain = {"nvcc": nvcc_build}
    if ccbin:
        toolchain["host_compiler"] = subprocess.run(  # noqa: S603 - the host compiler the caller chose
            [ccbin, "--version"], check=True, capture_output=True, text=True
        ).stdout.splitlines()[0]
    bid = build_id(lib_dir, cfg, tk, toolchain)
    out_dir = out_root.absolute() / name
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {t: out_dir / f"{name}-{bid}-{t}.fatbin" for t in targets}
    tools = os.pathsep.join(str(d) for d in (nvcc.parent, nvcc.parent.parent / "nvvm" / "bin") if d.is_dir())
    env = dict(os.environ, PATH=f"{tools}{os.pathsep}{os.environ.get('PATH', '')}")

    def one(target: str) -> None:
        if files[target].is_file():  # same build id: same bytes
            return
        tmp = files[target].with_suffix(".tmp")
        print(f"{name} {target} ...", flush=True)
        subprocess.run(nvcc_cmd(nvcc, cfg, target, tmp, ccbin), check=True, env=env, cwd=lib_dir)  # noqa: S603 - nvcc, our flags
        tmp.replace(files[target])

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, targets))
    (lib_dir / "manifest.toml").write_text(manifest_text(lib_dir, bid, tk, cfg, toolchain, files))
    size = sum(p.stat().st_size for p in files.values()) / 2**20
    print(f"{name}@{bid}: {len(files)} targets, {size:.1f} MB in {out_dir}")
    if subset is not None:
        print("note: partial manifest (--targets); rebuild all targets before committing it")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("libs", nargs="*", help="library names (default: all with a build.toml)")
    ap.add_argument("--targets", help="comma-separated subset of the build.toml targets, e.g. sm_89")
    ap.add_argument("--jobs", type=int, default=4, help="parallel nvcc processes (default: 4)")
    ap.add_argument("--cuda-home", type=Path, help="CUDA toolkit (default: $CUDA_HOME, else nvcc on the PATH)")
    ap.add_argument("--ccbin", help="host compiler for nvcc (default: nvcc's own choice)")
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "kernels", help="output root (default: build/kernels)")
    a = ap.parse_args()
    subset = [t for t in a.targets.split(",") if t] if a.targets else None
    nvcc = find_nvcc(a.cuda_home)
    for name in a.libs or sorted(p.parent.name for p in LIBS.glob("*/build.toml")):
        build_lib(name, nvcc, a.jobs, a.ccbin, a.out, subset)


if __name__ == "__main__":
    main()

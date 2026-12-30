# Contributing

Bug reports and small, focused pull requests are welcome. For a larger change open an issue first.

```bash
git clone https://github.com/kleinicke/camelSplat.git && cd camelSplat
uv sync                          # Python, PyTorch and the tools (https://docs.astral.sh/uv)
tools/check.sh                   # ruff, the formatter and ty: no findings
uv run pytest -m "not slow"      # a minute or two; tests that need a GPU are skipped without one
```

- **Where code may come from.** Everything is Apache-2.0. Methods are written from their papers. Please do not copy from,
  or port, the original 3DGS repository or code built on it, whatever licence it states: say in the pull request what you
  worked from, and add a row to [docs/provenance.md](docs/provenance.md) for a new file.
- **Tests.** A change comes with a test that runs on the CPU in under a second; mark it `gpu` or `slow` if it cannot.
- **Numbers.** A claim about speed or quality needs the command, the card and the seed.
- **Small.** A new option has to be worth its place; often [a function](docs/experiments.md) is enough.

## Kernels

They are in `src/camelsplat/kernels/splat`. To build them you need a CUDA toolkit, 12.8 for the published ones, and
[GLM](https://github.com/g-truc/glm) at the commit named in `build.toml`:

```bash
git clone https://github.com/g-truc/glm src/camelsplat/kernels/splat/third_party/glm
git -C src/camelsplat/kernels/splat/third_party/glm checkout 2d4c4b4dd31fde06cfffad7915c2b3006402322f
uv run python tools/build_kernels.py splat        # into build/kernels, and writes the manifest
export CAMELSPLAT_KERNEL_PATH=$PWD/build/kernels   # these instead of the ones in the package
uv run pytest -m gpu
```

Leave the manifest and the binaries out of a pull request: the published ones are built by us, with one toolkit. Until
then the test that compares the manifest with the sources fails.

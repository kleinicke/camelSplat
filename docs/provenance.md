# Provenance: where every file comes from

Rule: no code from Inria's `gaussian-splatting` / `diff-gaussian-rasterization` / `simple-knn`, nor from paper
repositories built on them, whatever licence they state.
gsplat code (Apache-2.0) may be adapted with its header and a `NOTICE` entry. Every file added to the repository gets a
row here.

Files marked original are written from the sources named. Adapted files name the code base they come from. "gsplat" is
gsplat at `512d366b` (Apache-2.0): where a paper leaves a number open, the number there is taken, and the row says so.

| file | origin | written from |
|---|---|---|
| `src/camelsplat/ops/reference.py` | original | 3DGS paper (Kerbl et al. 2023), EWA splatting (Zwicker et al. 2001), the real SH basis formulas; near and far plane, the 0.3 px^2 low-pass and the clamp of the Jacobian as in gsplat's kernels |
| `src/camelsplat/render.py` | original | |
| `src/camelsplat/scene/gaussians.py` | original | 3DGS paper, section 5.1 (initialisation); learning rates, initial opacity and the root mean square distance to three neighbours as in gsplat's `simple_trainer.py`, its floor of 1e-7 (points at one place) as in gsplat's `init_utils.py`; the search for them, exact, by a balanced k-d tree, is own work with no source adapted; sorting along a Morton curve when the set is refined: the idea of HiGS (arXiv 2611.31918) and Faster-GS (arXiv 2602.09999), from the papers, no code used |
| `src/camelsplat/train/run.py`, `train/settings.py`, `train/loss.py` | original | 3DGS paper, sections 5.1 and 7.1 (loss, schedule); the final learning rate of the means as in gsplat's `simple_trainer.py` |
| `src/camelsplat/train/strategy.py` | original | 3DGS paper, section 5.2 (clone, split, prune, opacity reset; 0.0002, 1.6, every 100 and 3000 steps); the first and last step, the other thresholds and the unit of the gradient as in gsplat's `strategy/default.py` |
| `src/camelsplat/data/colmap.py` | original | COLMAP's documentation ("Output Format": the fields and their order); the widths of the binary fields and the numbers of the camera models are those COLMAP writes (BSD-3-Clause) |
| `src/camelsplat/data/view.py`, `data/load.py`, `src/camelsplat/strategies.py` | original | |
| `src/camelsplat/data/scene.py`, `data/synthetic.py` | original | the scene extent (1.1 times the largest distance of a camera from the mean) as in gsplat's `simple_trainer.py` |
| `src/camelsplat/eval/metrics.py` | original | SSIM (Wang et al. 2004), zero padding as in fused-ssim; LPIPS through the `lpips` package (BSD-2-Clause, optional dependency, not vendored) |
| `src/camelsplat/eval/protocols.py` | original | 3DGS paper (scenes, split, metrics); image folders and 8-bit renders as described in NerfBaselines (Kulhanek and Sattler 2024, section 4); LPIPS inputs as described in gsplat's `simple_trainer.py` |
| `src/camelsplat/io/ply.py` | original | the property names of the common 3DGS PLY layout (a file format, read by all viewers), as in gsplat's `exporter.py` |
| `src/camelsplat/cli.py`, `src/camelsplat/__main__.py`, `src/camelsplat/check.py`, `src/camelsplat/recipe.py`, `tests/*` | original | |
| `tests/cuda_on_cpu.h`, `tests/host_kernels.py` | original | the language extensions of the CUDA programming guide, as far as the kernels use them, on CPU threads |
| `src/camelsplat/view.py` | original | calls viser (Apache-2.0, optional dependency) for the page; none of its code, nor of gsplat's or nerfview's viewer, is copied |
| `src/camelsplat/ops/cuda.py` | original | the host steps of gsplat's rasterisation (count, prefix sum, emit, sort, offsets), written again in PyTorch from the kernels' interfaces |
| `src/camelsplat/train/fused.py` | original | the order of kernel calls in the fused trainer of our gsplat fork, written again on `ops/cuda.launch`; no host code taken over |
| `src/camelsplat/_kernels.py`, `tools/build_kernels.py` | adapted from fastforks (`_core/kernels.py`, `tools/build_kernels.py`), our own code | |
| the other `src/camelsplat/kernels/splat/*.cu`, `*.cuh`, `common.h` | adapted from `fastforks/gsplat@cuda-kernels` (`fb483e3`), which is gsplat (Apache-2.0) plus our patches | headers kept; `NOTICE` entry; entry points made `extern "C"` and non-templated |
| `src/camelsplat/kernels/splat/ssim.cu` | adapted from `fastforks/fused-ssim@278f03a` (fork of `rahul-goel/fused-ssim`, MIT) | MIT notice kept; `NOTICE` entry; kernels `fusedssimCUDA` / `fusedssim_backwardCUDA` made `extern "C"` entry points, mean-SSIM + L1 path only |
| `src/camelsplat/kernels/splat/raster_wide.cu`, `mcmc.cu`, `quat.cuh`, `footprint.cuh` | original | `raster_wide.cu`: entry points for 4 and 8 channels over the templates of `raster.cu`; `mcmc.cu`: 3DGS as MCMC, section 3.3; the generator Philox (Salmon et al. 2011) |
| the state of the backward pass in `raster.cu` (one value per pixel) | original | an idea of SprintGS (arXiv 2611.33796, section 4.3), derived again for these kernels from the paper; no code of it was read |
| `src/camelsplat/kernels/splat/build.toml`, `manifest.toml` | original | |
| `src/camelsplat/train/mcmc.py` | original | 3DGS as MCMC (Kheradmand et al. 2024), sections 3.3 to 3.5 (noise, relocation, regularisers, their weights); initial opacity and scale, the last round, the cap of 51 copies, means instead of sums, the unit of length and which of Adam's moments start again as in gsplat |
| `src/camelsplat/train/mip.py`, the antialiased path in `render.py` | original | Mip-Splatting (Yu et al. 2024), sections 5.1, 5.2 and 6.1; what the paper leaves open is our choice, listed in the file |
| `src/camelsplat/train/budget.py` | original | the idea of Taming 3DGS (Mallick et al. 2024, sections 3.2 and 3.3), a growth curve to a fixed budget; not its score formula. Long-axis cuts (`strategy.py::halves`): the idea of Deng et al. 2025 (arXiv 2508.12313), from the paper |
| AbsGS gradients (`absgrad` in `ops/`, `train/strategy.py`) | original | AbsGS (Ye et al. 2024), the absolute-gradient sum |
| `src/camelsplat/train/schedule.py` | original | DashGaussian (Chen et al. 2025), section 4.2: the resolution schedule from the image spectrum; levels, coarsest size, end and the squared spectrum are ours |
| `src/camelsplat/train/refine.py` | original | camera pose and per-image appearance refinement as in common practice (gsplat's options as the interface reference, no code); learning rate, start and penalty weight of the camera refinement are ours; bilateral grid from Wang et al. 2024 ("Bilateral Guided Radiance Field Processing"), section 3.3, with the sizes and weights of gsplat's trainer |
| `src/camelsplat/eval/repeat.py`, `eval/table.py` | original | |
| `src/camelsplat/data/sfm.py`, `data/_colmap_worker.py` | original | the public interface of pycolmap (BSD-3-Clause, optional dependency); which way is up: own work |
| `src/camelsplat/train/average.py` | original | averaged stochastic gradient descent (Polyak and Juditsky 1992) |
| `src/camelsplat/train/dropout.py` | original | the idea of dropout (Srivastava et al. 2014, with its scaling at test time), known for splatting from training with few views; no code |
| `src/camelsplat/compat/nerfstudio.py` | original | nerfstudio's plugin interface (Apache-2.0) |
| `examples/custom_loss/*`, `docs/*`, `README.md` and the other files at the top, `.github/*`, `tools/check.sh`, every `__init__.py`, `py.typed` | original | |
| `src/camelsplat/io/spz.py` | the packing of rotations and SH adapted from Niantic's `spz` (`load-spz.cc`, MIT) | MIT notice kept; `NOTICE` entry; the layout from the format description in its README |
| `src/camelsplat/io/sog.py` | original | the SOG format description on the PlayCanvas developer site |
| `src/camelsplat/compat/gsplat.py` | original | gsplat's public `rasterization` signature (Apache-2.0), implemented over camelSplat's ops |
| `src/camelsplat/compat/original.py`, `tests/test_compat_original.py`, `tests/original_scene.py` | original | names, shapes and meaning of the arguments and results as used by gsplat's wrapper at `512d366b` (Apache-2.0): `rasterization_inria_wrapper`, `get_projection_matrix`, and the unit of the screen-space gradient in `DefaultStrategy`; the 3DGS paper. The original rasteriser and its forks were not read |

GLM (MIT) is needed to build the kernels. It is fetched at build time at the commit pinned in `build.toml` and is
not in the repository.

## The two forks

`fastforks/gsplat@cuda-kernels` is gsplat `512d366b` (Apache-2.0) with our patches. The kernels
adapted from it keep gsplat's header and have a `NOTICE` entry. The tile test in `accutile.cuh` is gsplat's code, moved
into a header of its own; the method is SpeedySplat's (arXiv 2412.00578).

`fastforks/fused-ssim@278f03a` is `rahul-goel/fused-ssim` (MIT) with our patches. `ssim.cu` keeps its notice.


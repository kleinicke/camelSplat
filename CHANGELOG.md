# Changelog

Names in the public interface may change until 1.0; every such change is listed here.

## 0.1.0 (2026-12-30)

The first release.

- `camelsplat train`: a COLMAP scene or a folder of photos to a `.ply`, with a score on held-out photos. Strategies:
  `budget` (default, one million Gaussians), `classic` (3DGS, optionally with AbsGS gradients), `mcmc`.
- The same in Python: `camelsplat.fit` with a loss and a strategy of your own as functions, or `camelsplat.Run` for a loop
  of your own; `camelsplat train --recipe` runs such a file from the command line.
- Cameras from photos with COLMAP. The lens model is `OPENCV` from ten photos per camera on, `SIMPLE_RADIAL` below.
- CUDA kernels in the package for GTX 16, RTX 20, 30, 40 and 50 and the data-centre cards of the same generations; a
  reference tier in plain PyTorch for everything else.
- The result is the mean of the Gaussians over the last twentieth of a run, 0.2 dB better than those of the last step.
- Mip-Splatting filters, camera refinement, exposure correction, dropout, a resolution schedule, bit-identical runs.
- Drop-in rasterisers for code written for gsplat or for the original 3DGS rasteriser, and a nerfstudio method.
- PLY, SPZ and SOG files, and a viewer in the browser.
- The nearest neighbours of the first points, which give the first scales, come from an exact search in boxes instead of
  a comparison of all pairs: no long wait before the first step.

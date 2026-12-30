# Using camelSplat in your own trainer

Keep your training loop, losses, optimisers and densification; exchange the renderer. Tensors on a CUDA device are
rendered by the kernels, all others by the slow pure PyTorch tier, which is good for a test on a small scene.

## Code written for gsplat

```python
# from gsplat import rasterization
from camelsplat.compat.gsplat import rasterization
```

Arguments, results and `meta` are gsplat's, so `gsplat.strategy.DefaultStrategy` and `MCMCStrategy` go on working.
Leave the other gsplat imports as they are, and gsplat installed: the strategies are its own. In `simple_trainer.py` of
gsplat's examples, the line to exchange is:

```python
# from gsplat.rendering import rasterization, RasterizeMode
from camelsplat.compat.gsplat import rasterization
from gsplat.rendering import RasterizeMode
```

That is all it needs. One more line saves work: such trainers keep the SH coefficients as two parameters and join them
for every render. Here the pair itself is accepted, so nothing has to be copied:

```python
# colors = torch.cat([sh0, shN], 1)
colors = (sh0, shN)
```

Covered: any number of cameras and channels, SH or plain colours, `extra_signals`, the depth modes `D`, `ED`, `RGB+D` and
`RGB+ED`, backgrounds, `absgrad`, `rasterize_mode="antialiased"`, `covars`, batches of scenes (with one set of SH
coefficients `[N, K, 3]` for all of them, as in gsplat's main branch), gradients for the camera poses.

- `meta["radii"]` has two values per Gaussian, one for each image axis, as gsplat has it from 1.5 on. If the installed
  gsplat is older, it has one, as there. gsplat 1.5.3 makes them smaller for faint Gaussians, camelSplat does not (5.1
  instead of 4.7 pixels on average in one test), which matters for `radius_clip` and `refine_scale2d_stop_iter`.
- `DefaultStrategy` of gsplat 1.5.3 (July 2025) never resets the opacities, with any renderer
  ([issue 797](https://github.com/nerfstudio-project/gsplat/issues/797)): expect other results than with 1.5.2 or with the
  main branch, where it does.
- Pass `packed=False` as gsplat's trainer does. gsplat's default, `True`, works but costs extra copies here.
- Up to eight channels are drawn in one pass, so depth next to the colour (`"RGB+ED"`) costs next to nothing.

**nerfstudio:** in an environment of its own, install camelSplat without the `view` extra (nerfstudio 1.1.5 pins an older
viser) and `pip install nerfstudio`. Then `ns-train camelsplat` is splatfacto rendered by camelSplat.

## Code written for the original 3DGS rasteriser

```python
# from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from camelsplat.compat.original import GaussianRasterizationSettings, GaussianRasterizer
```

A call returns the image and the radii, and `means2D.grad` receives the gradient that densification reads. `shs` too may
be a pair, `(first_row, others)`, instead of the joined tensor. If your code uses a modified rasteriser that returns
more, ask for it by name instead of position:

```python
out = GaussianRasterizer(settings).render(
    means3D=xyz,
    means2D=screen,
    shs=features,
    opacities=opacity,
    scales=scales,
    rotations=rotations,
    depth=True,
    extras={"semantics": semantics},
    absgrad=True,
)
out.image, out.alpha, out.depth, out.extras["semantics"]  # [H, W, 3], [H, W], [H, W], [H, W, E]
out.means2d_abs  # after backward(): the absolute gradients of AbsGS, in pixels; times (W / 2, H / 2) in the units of screen.grad
```

Gaussians beyond the far plane are drawn here, and quaternions are normalised for you.
For the distances to the nearest neighbours that initialise the scales, use
`camelsplat.scene.gaussians.knn_mean_distance`.

## What raises an error

Nothing falls back silently: what is not covered raises `NotImplementedError` and names the option.

| | |
|---|---|
| `camelsplat.compat.gsplat` | `camera_model` other than `"pinhole"`, distortion coefficients, `with_ut`, `with_eval3d`, `rays`, rolling shutter, `distributed`, `segmented`, `sparse_grad`, `return_normals`, the hit-distance modes (`"d"`, `"Ed"`, `"RGB-d"`, `"RGB-Ed"`), `extra_signals_sh_degree`, `global_z_order=False`, `renderer_config`, `ut_params` |
| the same, on the GPU only | `tile_size` other than 16, SH coefficients of other than three channels, `backward()` with `Ks` that require a gradient |
| `camelsplat.compat.original` | `prefiltered`, `debug`, `cov3D_precomp`, a `campos` that is not the centre of `viewmatrix` |

gsplat's tile lists (`meta["isect_ids"]` and the like) are not in `meta`; reading them is a `KeyError`.

## What to expect

Only rendering and its gradient get faster. In gsplat's example trainer (garden, 7,000 steps, RTX 5060 Ti) they were 44 %
of the GPU time with gsplat's renderer, PyTorch's Adam 23 % and the concatenation of `sh0` and `shN` 15 %. The second
changed line removes the last; Adam stays what it is. So look at the rest of your step too:

- `torch.optim.Adam(..., fused=True)` is PyTorch's faster form, if your trainer does not use it yet.
- Three quarters of Adam's work are the 45 higher SH coefficients of each Gaussian.
- Reading a value every step (`loss.item()`, a progress bar) makes the CPU wait for the GPU.
- Decode the photos once and keep them in memory (`--cache_images` in recent versions of gsplat's trainer).

camelSplat's own trainer avoids all of this by updating the parameters inside the backward kernels. If your method can
be written as [a loss or a rule for its trainer](experiments.md), that is the faster way.

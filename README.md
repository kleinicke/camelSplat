# camelSplat

Gaussian splatting that trains fast on one NVIDIA GPU. Photos or a COLMAP scene go in, a `.ply` that every splat viewer
opens comes out. The code is short enough to read. Your own losses, rules for adding and removing Gaussians,
and networks that change them need no fork; another optimiser or another kernel does. The name: a camel carries a
Gaussian on its back, and this one is in camelCase; in code it is `camelsplat`.

Nine Mip-NeRF 360 scenes, 30,000 steps, one RTX 5060 Ti (2026-12-28 and 29), all four trained on the same photos:

| | training | PSNR | SSIM | LPIPS | Gaussians | peak GPU memory |
|---|---|---|---|---|---|---|
| gsplat (`512d366b`), preset `default` | 1422 s | 27.70 | 0.825 | 0.201 | 3.2 M | 4.9 GiB |
| gsplat, preset `mcmc` | 926 s | 27.91 | 0.829 | 0.204 | 1.0 M | 1.4 GiB |
| camelSplat, the strategy of gsplat's default (`--strategy classic`) | 378 s | 27.89 | 0.830 | 0.198 | 3.2 M | 4.0 GiB |
| camelSplat, default | 193 s | 28.26 | 0.837 | 0.191 | 1.0 M | 1.8 GiB |

One seed. How this was measured, every scene and what speaks against the table: [docs/benchmarks.md][benchmarks].

## Install

```bash
pip install "camelsplat[poses,view]"   # in a virtual environment
camelsplat check                       # what works on this machine, and how to fix what does not
```

`poses` finds the cameras of your photos with COLMAP, `view` shows scenes in the browser; you can leave them out. On
Windows first install PyTorch with CUDA from <https://pytorch.org>.

You need Python 3.11 to 3.14 (COLMAP has no package for 3.15 yet), an NVIDIA GPU from the RTX 20 or GTX 16 series on and
driver 580 (570 is enough for a PyTorch built for CUDA 12.8), or newer of both; no CUDA toolkit, the kernels are in the
package. Without a GPU, `camelsplat train --synthetic --steps 300 --out try` still shows that it works.

## Use

```bash
camelsplat train my-photos                                 # a folder of photos: COLMAP finds the cameras first
camelsplat train garden --images images_4 --out garden-out # a COLMAP scene: garden/sparse/0, garden/images_4
camelsplat view out/gaussians.ply                          # look at it in the browser
camelsplat convert out/gaussians.ply garden.sog            # a small file, for the web
```

Take 50 to 300 photos of something that stands still, in steady light, walking around it or through it: sharp ones, each
showing more than half of what the one before shows. In the viewer drag to look around, scroll to come closer, and walk
with the keys W, A, S and D.

The result is in the folder `out`; `--out` names another one, and every scene needs its own. From photos, camelSplat
makes two folders beside them, `my-photos/colmap` and `my-photos/undistorted`; it trains on the second and uses that one
again the next time. Whoever you send the `.sog` to drags it into the page of
[SuperSplat](https://superspl.at/editor), and needs nothing installed. What the options are for, and when to use them:
[docs/usage.md][usage].

## Your own experiment

An experiment is a Python function, not a fork:

```python
import camelsplat as cs


def loss(run, view):  # the usual loss, plus: Gaussians should be flat discs
    out, size = run.render(view), run.gaussians.get("scales")
    return cs.image_loss(out.image, view.image) + 0.05 * (size.amin(-1) / size.amax(-1)).mean()


train, test = cs.load_scene("garden", images="images_4").split()
gaussians = cs.fit(train, loss=loss)  # strategy= takes your own rule for adding and removing
print(cs.evaluate(gaussians, test))
cs.save(gaussians, "garden.ply")
```

Without `loss=` this is what `camelsplat train` does. Terms on the picture, on depth, on up to four more values computed
per Gaussian, and on the positions, shapes and opacities of the Gaussians use the fast path. Terms on their colours,
learned attributes of your own, learned cameras and moving scenes take a slower one; the log says when and why. More:
[14 experiments][experiments].

## In a trainer written for gsplat

Exchange the import; arguments, results and `meta` stay, and so do gsplat's strategies (gsplat stays installed for them):

```python
# from gsplat import rasterization
from camelsplat.compat.gsplat import rasterization

renders, alphas, meta = rasterization(
    means, quats, scales, opacities, colors, viewmats, Ks, width, height, sh_degree=3, packed=False
)
```

On two scenes, with 7,000 steps, gsplat's own trainer runs 1.15 times faster with this one line, and 1.35 times faster
with a second one that passes the SH coefficients as they are stored, `colors=(sh0, shN)`, instead of joining them. The
images are equally good ([how it was measured][own-trainer-test]). What it covers, and the same for code written for the
original 3DGS rasteriser: [docs/your-own-trainer.md][your-own-trainer].

## Limits

- Tested on Linux with RTX 50 cards and with four older ones: RTX 2060, 2070, 3060 and 4070. Kernels for GTX 16 and for
  data-centre cards are included but untested. Windows is untested.
- Not the fastest trainer there is: InstantGS and PERF-GS, built for very short runs, come to the quality of the default
  in 10 and 56 seconds on the same card ([numbers][benchmarks]). Short runs are what the next version is about.
- There are no meshes yet, only Gaussians.
- One GPU, one scene at a time.
- No masks yet: photos with transparent parts are refused, a folder of masks is not used.
- Photos with lens distortion have to be undistorted. `camelsplat train` does that itself for a folder of photos. For a
  COLMAP scene `camelsplat poses SCENE --undistort` does it, but finds the cameras anew and replaces those in
  `SCENE/sparse/0`.
- Without an NVIDIA GPU, Macs included, there is only the slow reference tier in plain PyTorch, for reading and testing.
- Version 0.1: names may still change; the [changelog][changelog] says so when they do.

## Licence

Apache-2.0: you may use camelSplat commercially. The extra `poses` installs COLMAP's package `pycolmap` (BSD licence),
whose binary contains parts of SuiteSparse under the GPL (seen in version 4.2.1). The GPL does not restrict running it; it
has conditions for passing it on, for example inside a product. camelSplat contains none of it, and does not need it for
scenes that have cameras.

No code comes from the original 3DGS repository or from paper repositories built on it: those methods are written again
from their papers. Credits are in [NOTICE][notice], the origin of every file is in [docs/provenance.md][provenance]. Not
affiliated with or endorsed by Inria, the Max Planck Institute for Informatics, the nerfstudio project, Niantic or
PlayCanvas.

Bugs and questions: [issues](https://github.com/kleinicke/camelSplat/issues), with the output of `camelsplat check`.
Changes: [CONTRIBUTING.md][contributing].

[benchmarks]: https://github.com/kleinicke/camelSplat/blob/main/docs/benchmarks.md
[usage]: https://github.com/kleinicke/camelSplat/blob/main/docs/usage.md
[experiments]: https://github.com/kleinicke/camelSplat/blob/main/docs/experiments.md
[own-trainer-test]: https://github.com/kleinicke/camelSplat/blob/main/docs/benchmarks.md#in-gsplats-own-trainer
[your-own-trainer]: https://github.com/kleinicke/camelSplat/blob/main/docs/your-own-trainer.md
[changelog]: https://github.com/kleinicke/camelSplat/blob/main/CHANGELOG.md
[notice]: https://github.com/kleinicke/camelSplat/blob/main/NOTICE
[provenance]: https://github.com/kleinicke/camelSplat/blob/main/docs/provenance.md
[contributing]: https://github.com/kleinicke/camelSplat/blob/main/CONTRIBUTING.md


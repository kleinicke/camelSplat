# Benchmarks

What the numbers in the README are and how to get them again. Commits of camelSplat on this page are from the repository
it was developed in, which is not public; commits of other projects are from their public repositories.

## Mip-NeRF 360, nine scenes

2026-12-28 and 29, one RTX 5060 Ti (16 GB), Linux, 30,000 steps, one seed, every eighth photo held out. gsplat is its
own trainer, `simple_trainer.py` at `512d366b` with PyTorch 2.14.1, with its preset `default` and with `mcmc` and one
million Gaussians; the SSIM of its loss, here and in all runs of its trainer below, comes from [our faster
fork](https://github.com/fastforks/fused-ssim) of the package it asks for (the same gradients, 1.6 % less time in all).
camelSplat is at `c1f4ebb` (the default in garden and room at `6585183`, which trains the same way) with PyTorch 2.15
and the published kernels, built with CUDA 12.8. All four trained on the same pixels: the PNG photos that gsplat's
trainer makes from the full-size ones, a quarter of the size outdoors and half indoors. One program at a time on the
GPU. Training times leave out loading and scoring. Memory is PyTorch's peak allocation during training. LPIPS is with
VGG. Each trainer scored its own images.

| mean of nine scenes | training | PSNR | SSIM | LPIPS | Gaussians | peak memory |
|---|---|---|---|---|---|---|
| gsplat, `default` | 1422 s | 27.70 | 0.825 | 0.201 | 3.22 M | 4.9 GiB |
| camelSplat `--strategy classic` | 378 s | 27.89 | 0.830 | 0.198 | 3.18 M | 4.0 GiB |
| gsplat, `mcmc`, 1M | 926 s | 27.91 | 0.829 | 0.204 | 1.00 M | 1.4 GiB |
| camelSplat, default | 193 s | 28.26 | 0.837 | 0.191 | 1.00 M | 1.8 GiB |

| PSNR | garden | bicycle | stump | flowers | treehill | room | counter | kitchen | bonsai |
|---|---|---|---|---|---|---|---|---|---|
| gsplat, `default` | 27.67 | 25.57 | 26.81 | 21.97 | 22.88 | 31.81 | 29.13 | 31.29 | 32.16 |
| camelSplat `--strategy classic` | 27.84 | 25.84 | 27.00 | 21.95 | 22.86 | 32.01 | 29.36 | 31.94 | 32.26 |
| gsplat, `mcmc`, 1M | 27.24 | 25.56 | 26.88 | 22.00 | 23.47 | 32.49 | 29.43 | 31.48 | 32.60 |
| camelSplat, default | 27.98 | 25.80 | 27.30 | 21.94 | 23.23 | 32.95 | 29.64 | 32.50 | 32.96 |

| LPIPS | garden | bicycle | stump | flowers | treehill | room | counter | kitchen | bonsai |
|---|---|---|---|---|---|---|---|---|---|
| gsplat, `default` | 0.104 | 0.200 | 0.205 | 0.325 | 0.313 | 0.193 | 0.178 | 0.114 | 0.177 |
| camelSplat `--strategy classic` | 0.100 | 0.196 | 0.204 | 0.325 | 0.312 | 0.188 | 0.175 | 0.110 | 0.171 |
| gsplat, `mcmc`, 1M | 0.135 | 0.218 | 0.214 | 0.332 | 0.320 | 0.171 | 0.164 | 0.114 | 0.165 |
| camelSplat, default | 0.112 | 0.219 | 0.197 | 0.314 | 0.305 | 0.163 | 0.154 | 0.103 | 0.150 |

| seconds | garden | bicycle | stump | flowers | treehill | room | counter | kitchen | bonsai |
|---|---|---|---|---|---|---|---|---|---|
| gsplat, `default` | 2019 | 2129 | 1769 | 1386 | 1425 | 982 | 947 | 1284 | 856 |
| camelSplat `--strategy classic` | 562 | 543 | 385 | 357 | 350 | 282 | 277 | 406 | 239 |
| gsplat, `mcmc`, 1M | 700 | 764 | 736 | 817 | 810 | 1033 | 1300 | 1115 | 1057 |
| camelSplat, default | 174 | 145 | 133 | 152 | 143 | 209 | 258 | 283 | 237 |

Against gsplat's default the default of camelSplat takes 7.3 times less time (geometric mean; from 3.6 times in bonsai
to 14.7 in bicycle) and 0.42 of the memory (from 0.17 in bicycle to 1.09 in bonsai), because it needs fewer Gaussians
and because each step is faster. `classic`, which adds and removes Gaussians by the same rule as gsplat's default, shows
the second part alone: 3.7 times (3.2 to 4.6). Against gsplat's `mcmc` the default is 4.9 times as fast (3.9 to 5.7).
Both end with a million Gaussians, but gsplat has them by step 8,000 and camelSplat only at step 15,000. With the same
rule on both sides (`--strategy mcmc`, [below](#which-strategy-and-how-many-gaussians), on the photos of the dataset) it
is 3.1 times (2.9 to 3.3).

The commands, for garden (`gsplat` is a checkout of its repository; its trainer makes the folder `images_4_png` on its
first run):

```bash
python gsplat/examples/simple_trainer.py default --disable_viewer --lpips_net vgg \
    --data_dir garden --data_factor 4 --max_steps 30000 --eval_steps 30000 --save_steps 30000
python gsplat/examples/simple_trainer.py mcmc --strategy.cap-max 1000000 --disable_viewer --lpips_net vgg \
    --data_dir garden --data_factor 4 --max_steps 30000 --eval_steps 30000 --save_steps 30000
camelsplat train garden --images images_4_png --lpips
camelsplat train garden --images images_4_png --lpips --strategy classic
```

What to keep in mind:

- One seed, and no run was repeated. In December, with an earlier version on an RTX 5070 Ti and the photos of the dataset,
  two more seeds moved camelSplat's nine-scene means by up to 0.07 dB (0.04 with the default strategy) and a single scene
  by up to 0.5 dB.
- The two programs compute SSIM differently at the borders of the image: on gsplat's images camelSplat's is 0.002 to 0.005
  higher outdoors and about the same indoors. Scored alike, gsplat's means would be 0.001 to 0.002 higher, and `classic`
  and gsplat's `mcmc` equal in SSIM.
- Not in every scene is the default ahead: gsplat's default has the lower LPIPS in garden and bicycle, with five to six
  times as many Gaussians, and a PSNR 0.02 dB higher in flowers; its `mcmc` has the higher PSNR in flowers and treehill
  and a slightly lower LPIPS in bicycle. With `--budget 2000000` LPIPS falls in all nine scenes, see
  [below](#which-strategy-and-how-many-gaussians).
- The photos matter as much as the method: on the small photos that come with the dataset, as papers use them, the default
  scores 27.96 dB instead of 28.26. Compare only numbers from the same photos.
- The default strategy was developed on garden and room. Two later changes, the growth curve and the mean at the end,
  were tried on four scenes each and kept after a comparison on all nine. Four scenes that nothing was tried on follow.
- camelSplat's result is the mean of the Gaussians over the last 5 % of the run, gsplat's the last step. That is worth
  about 0.2 dB with the default strategy and 0.1 to 0.5 dB with `classic` (two scenes).
- gsplat decodes one photo file per step, in worker processes (its `--cache_images` was off, as by default); camelSplat
  decodes the photos once and keeps them on the GPU. camelSplat's memory includes them, 0.3 to 1.2 GiB here: that is why
  gsplat's `mcmc` needs less.
- During seven of the nine `mcmc` runs of gsplat, all but garden and room, other programs worked on the CPU. How much
  longer that made them was not measured; the 926 s and the 4.9 times may be a little too high.

## Four scenes that no setting was chosen on

2026-12-29, RTX 5060 Ti (16 GB), camelSplat at `b0d906c`, 30,000 steps, one seed, the photos and cameras that the authors
of 3DGS published for Tanks and Temples (truck, train) and Deep Blending (drjohnson, playroom), every eighth photo held
out. The first row is the table of the [3DGS paper](https://arxiv.org/abs/2308.04079).

| | | truck | train | drjohnson | playroom | mean |
|---|---|---|---|---|---|---|
| PSNR | 3DGS, published | 25.19 | 21.10 | 28.77 | 30.04 | 26.27 |
| | camelSplat `--strategy classic` | 25.46 | 21.90 | 29.25 | 30.19 | 26.70 |
| | camelSplat, default | 25.94 | 21.78 | 29.82 | 30.24 | 26.94 |
| LPIPS | camelSplat `--strategy classic` | 0.146 | 0.200 | 0.240 | 0.241 | 0.207 |
| | camelSplat, default | 0.121 | 0.174 | 0.234 | 0.229 | 0.190 |
| training | camelSplat `--strategy classic` | 319 s | 218 s | 327 s | 263 s | |
| | camelSplat, default | 159 s | 192 s | 137 s | 142 s | |

```bash
camelsplat train truck --protocol tnt-nvs --lpips
camelsplat train playroom --protocol deepblending --lpips
```

## Older cards

2026-12-25, the package as `pip` installed it then (at `ea9efdc`, for the RTX 2070 at `7a581dc`; since then the training
has changed as well: the Gaussians are sorted in memory, Adam's moments have 16 bits and the result is a mean), PyTorch
2.16.0+cu132, Linux. `camelsplat train garden --images images_4`, the small photos of the dataset, not the PNG photos of
the first section: 30,000 steps, one million Gaussians, one run on each card.

| garden | training | PSNR | peak memory |
|---|---|---|---|
| RTX 2060 | 448 s | 27.51 | 1.66 GiB |
| RTX 2070 | 357 s | 27.52 | 1.67 GiB |
| RTX 3060 | 357 s | 27.50 | 1.66 GiB |
| RTX 4070 | 179 s | 27.53 | 1.66 GiB |

Other cards have not been tried.

## In gsplat's own trainer

2026-12-28, RTX 5060 Ti (16 GB), PyTorch 2.14.1, camelSplat at `5cd0fd2`. The trainer is gsplat's `simple_trainer.py`
at `512d366b` with its default strategy, 7,000 steps, garden at a quarter and room at half of the original size, on
the PNG photos that the trainer makes for itself. "One line": the import of `rasterization` is exchanged. "Two lines":
also `colors = (splats["sh0"], splats["shN"])` instead of `torch.cat([splats["sh0"], splats["shN"]], 1)`. Mean of
three seeds, the variants taking turns, every run alone on the GPU.

| | garden, training | garden, PSNR | room, training | room, PSNR | faster (geometric mean) |
|---|---|---|---|---|---|
| gsplat | 223 s | 26.20 | 163 s | 29.66 | |
| one line | 202 s | 26.20 | 135 s | 29.66 | 1.15 times |
| two lines | 156 s | 26.20 | 128 s | 29.68 | 1.35 times |

SSIM and LPIPS differ by at most 0.001, peak memory by at most 1 %. In garden the renderer takes about half the time it
took (46 s of GPU time instead of 87 s); the optimiser (48 s) and the loss (4 s) are the trainer's and stay. With one
line 12 s of additional copies take back part of the gain; the second line removes them and the joining of the
coefficients (31 s). camelSplat's own trainer gains more because it replaces the optimiser and the loss too.

gsplat's other strategy works with the exchanged import as well: preset `mcmc`, one million Gaussians, 7,000 steps, one seed,
camelSplat at `f68ea08` (2026-12-29): garden 25.87 dB in 118 s against 25.86 dB in 137 s, room 30.17 dB in 147 s against
30.21 dB in 197 s.

## Against Faster-GS

2026-12-28, RTX 5060 Ti (16 GB), camelSplat at `6585183` (with two million Gaussians on 2026-12-29 at `f68ea08`),
30,000 steps, one seed, all on the dataset's own `images_4` and `images_2` (not the PNG photos of the first section),
all images scored by the same program. [Faster-GS](https://github.com/nerficg-project/faster-gaussian-splatting) is 3D
Gaussian Splatting rewritten for speed; its main version (`c82a9dc`) and its branch with a fused rasteriser
(`7784c92`) ran in their framework, `nerficg` at `ccb5c92`, with their own settings. They find their number of
Gaussians themselves, camelSplat's default stays at one million.

| | | garden | bicycle | room | bonsai | mean |
|---|---|---|---|---|---|---|
| training | Faster-GS | 894 s | 898 s | 420 s | 362 s | |
| | Faster-GS, fused | 750 s | 758 s | 369 s | 315 s | |
| | camelSplat | 173 s | 145 s | 208 s | 238 s | |
| | camelSplat, `--budget 2000000` | 256 s | 213 s | 298 s | 342 s | |
| PSNR | Faster-GS | 27.52 | 25.27 | 31.58 | 32.10 | 29.12 |
| | Faster-GS, fused | 27.45 | 25.28 | 31.70 | 32.17 | 29.15 |
| | camelSplat | 27.63 | 25.38 | 32.67 | 32.67 | 29.59 |
| | camelSplat, `--budget 2000000` | 27.88 | 25.52 | 32.70 | 32.78 | 29.72 |
| LPIPS | Faster-GS | 0.106 | 0.203 | 0.217 | 0.203 | 0.182 |
| | Faster-GS, fused | 0.106 | 0.204 | 0.217 | 0.203 | 0.183 |
| | camelSplat | 0.121 | 0.228 | 0.190 | 0.180 | 0.180 |
| | camelSplat, `--budget 2000000` | 0.097 | 0.188 | 0.183 | 0.173 | 0.160 |
| Gaussians | Faster-GS | 4.2 M | 4.8 M | 1.3 M | 1.1 M | |
| | Faster-GS, fused | 4.2 M | 4.9 M | 1.3 M | 1.1 M | |
| | camelSplat | 1.0 M | 1.0 M | 1.0 M | 1.0 M | |

camelSplat takes less time on all four scenes, 3.1 times less than the main version and 2.7 times less than the fused one
(geometric means). Outdoors most of that comes from needing fewer Gaussians; in bonsai, where the numbers are nearly
equal, it is 1.5 and 1.3 times. The mean PSNR is 0.4 to 0.5 dB higher and the mean LPIPS equal, but not in each scene:
outdoors Faster-GS shows finer detail (LPIPS), with four to five times as many Gaussians, indoors camelSplat does. With two
million Gaussians camelSplat is ahead in PSNR and LPIPS in all four scenes and still takes 2.2 times less time than the main
version (bicycle 4.2, bonsai 1.1) and 1.9 times less than the fused one, which is a little faster in bonsai.

[FastGS](https://github.com/fastgs/FastGS) (`44e02a5`) has no numbers here. PyTorch for this card is newer than the
version it asks for; built with it, it stopped in all eight attempts, two per scene, with invalid memory accesses in its
renderer. The longest one reached step 28,370 of 30,000 in bonsai, after 291 s.

## Against PERF-GS

2026-12-29, RTX 5060 Ti (16 GB), camelSplat at `6585183` (default, on 2026-12-28) and `f68ea08` (three million), the
nine scenes with the photos of the dataset, one seed, all images scored by the same program. PERF-GS (Electronic Arts,
`ff964b0`) is a trainer built for short runs; the rows are three of its four presets. The fastest, `ultrafast`, needs
masks that NVIDIA licenses for non-commercial research and evaluation only; we did not run it.

| mean of nine scenes | training | PSNR | SSIM | LPIPS | Gaussians |
|---|---|---|---|---|---|
| PERF-GS, `balanced` | 42 s | 27.40 | 0.814 | 0.223 | 2.1 M |
| PERF-GS, `quality` | 56 s | 27.89 | 0.829 | 0.199 | 2.1 M |
| PERF-GS, `quality+` | 294 s | 28.20 | 0.832 | 0.191 | 2.1 M |
| camelSplat, default | 193 s | 27.96 | 0.826 | 0.207 | 1.0 M |
| camelSplat, `--budget 3000000 --dropout 0.1` | 366 s | 28.16 | 0.838 | 0.184 | 3.0 M |

**PERF-GS is the faster trainer:** its preset `quality` needs 3.4 times less time (geometric mean) for the same PSNR and a
better LPIPS, and `quality+` reaches 0.24 dB more in one and a half times camelSplat's time. Three million Gaussians with
dropout come close to `quality+` (0.04 dB less, better LPIPS) and take a quarter longer. Outdoors `quality` is ahead,
indoors camelSplat is, by 0.3 to 1.0 dB. The two are not equal in kind: PERF-GS fits one falloff of brightness towards the
corners per scene, and starts from points of a stereo step of its own, which its training time leaves out (the whole
command takes 99 s with `quality`).

## Against InstantGS

2026-12-29, RTX 5060 Ti (16 GB), camelSplat at `6585183`, one seed; [InstantGS](https://arxiv.org/abs/2612.29510) (Seoul
National University, December 2026) at `e2a14b9`, the median of three runs, with the settings of its README and with those
of its preset "Quality". The nine scenes with the photos of the dataset, all images scored by the same program.

| mean of nine scenes | training | PSNR | SSIM | LPIPS | Gaussians |
|---|---|---|---|---|---|
| InstantGS | 2.4 s | 27.33 | 0.822 | 0.217 | 1.5 M |
| InstantGS, Quality | 9.9 s | 28.16 | 0.834 | 0.195 | 3.3 M |
| camelSplat, default | 193 s | 27.96 | 0.826 | 0.207 | 1.0 M |
| camelSplat, `--budget 3000000 --dropout 0.1` | 366 s | 28.16 | 0.838 | 0.184 | 3.0 M |

**InstantGS is by far the fastest trainer we know:** Quality needs 19 times less time than camelSplat's default (geometric
mean) and scores 0.2 dB more. Outdoors it is ahead by 0.3 to 0.9 dB, with 4.2 to 5.5 million Gaussians; indoors the
default has the better PSNR in three of four scenes and the better LPIPS in all four. Its scores here are those of
its paper, within 0.01 dB in the mean. The whole command, with reading the photos and writing the file, takes 5 s, and
13 s with Quality; the card's memory in use reaches 4 GiB, and 10 GiB with Quality.

One more difference: its Gaussians are trained for another pixel filter than the one most viewers use, and its `.ply` packs
the colours in a way of its own. Converted and drawn the usual way, the model of garden lost 2.3 dB (eight photos); with
`cs.render(..., antialiased=True)` it looks as in its own renderer.

## Which strategy, and how many Gaussians

2026-12-28 and 29, RTX 5060 Ti (16 GB), the nine scenes with the photos of the dataset (`images_4` outdoors, `images_2`
indoors), 30,000 steps, one seed. The default ran at `6585183`, `classic` and `mcmc` at `7e749fa`, two and three million at
`f68ea08`; nothing between them was meant to change these runs.

| mean of nine scenes | training | PSNR | SSIM | LPIPS | Gaussians | peak memory |
|---|---|---|---|---|---|---|
| `--strategy classic` | 397 s | 27.61 | 0.819 | 0.212 | 3.4 M | 4.2 GiB |
| default | 193 s | 27.96 | 0.826 | 0.207 | 1.0 M | 1.8 GiB |
| `--strategy mcmc` | 296 s | 27.94 | 0.824 | 0.214 | 1.0 M | 1.8 GiB |
| `--budget 2000000` | 281 s | 28.02 | 0.833 | 0.186 | 2.0 M | 2.8 GiB |
| `--budget 3000000 --dropout 0.1` | 366 s | 28.16 | 0.838 | 0.184 | 3.0 M | 3.8 GiB |
| `--strategy mcmc`, as many as `classic` | 664 s | 28.22 | 0.837 | 0.184 | 3.4 M | 4.2 GiB |

| PSNR | garden | bicycle | stump | flowers | treehill | room | counter | kitchen | bonsai |
|---|---|---|---|---|---|---|---|---|---|
| `--strategy classic` | 27.52 | 25.37 | 26.65 | 21.61 | 22.48 | 31.74 | 29.19 | 31.67 | 32.23 |
| default | 27.63 | 25.38 | 26.94 | 21.64 | 22.85 | 32.67 | 29.53 | 32.31 | 32.67 |
| `--strategy mcmc` | 27.21 | 25.43 | 26.83 | 21.80 | 23.15 | 32.53 | 29.57 | 31.99 | 32.98 |
| `--budget 2000000` | 27.88 | 25.52 | 27.06 | 21.61 | 22.56 | 32.70 | 29.55 | 32.49 | 32.78 |
| `--budget 3000000 --dropout 0.1` | 27.87 | 25.70 | 27.33 | 22.09 | 22.95 | 32.81 | 29.58 | 32.49 | 32.62 |
| `--strategy mcmc`, as many as `classic` | 28.04 | 25.84 | 27.29 | 22.01 | 23.04 | 32.64 | 29.66 | 32.39 | 33.11 |

- Twice as many Gaussians give sharper detail in every scene (LPIPS) and take one and a half times as long; PSNR hardly
  moves. Three million with dropout gain 0.2 dB, in eight of the nine scenes, for 1.9 times the time.
- With one million, `mcmc` is no better than the default and takes 1.5 times as long. With as many Gaussians as `classic`
  ends up with it has the highest PSNR of the table, less than 0.1 dB above three million with dropout, for 1.8 times their time.

## Dropout, and few photos

Measured in December on an RTX 5070 Ti with an earlier growth curve of the same strategy: `--dropout 0.1` gained 0.26 dB at
3M (27.69 to 27.95) and nothing on the five scenes it was not developed on at 1M.

With few photos: 2026-12-28 (50 photos: 2026-12-29 at `473ec36`), RTX 5060 Ti, all nine scenes at `images_8`, 10,000
steps, one seed, the photos evenly spread over those that are not held out. The cameras and the first points come from
COLMAP's model of the whole scene (the points that at least two of the chosen photos see). That is easier than starting
from 12 photos alone, so the numbers compare these settings with each other, not with those of papers.

| PSNR (LPIPS) | 50 photos | 24 photos | 12 photos | training |
|---|---|---|---|---|
| default, 1M | 25.19 (0.166) | 21.56 (0.255) | 17.49 (0.397) | 48 to 54 s |
| `--dropout 0.1` | 25.72 (0.165) | 22.45 (0.237) | 18.39 (0.374) | 48 to 54 s |
| `--dropout 0.3 --budget 300000` | 25.85 (0.225) | 23.06 (0.267) | 19.02 (0.376) | 24 to 30 s |

## What fits

2026-12-29, RTX 5060 Ti (16 GB), camelSplat at `c1f4ebb`: training steps on random Gaussians that all views see entirely,
1280-pixel images, without photos, growth or the mean at the end. With three colour degrees 20M did not fit. A whole run on
garden with 15M (`images_4`, 4,000 steps) needed 12.8 GiB.

| | 1M | 5M | 10M | 15M | 20M | 30M |
|---|---|---|---|---|---|---|
| default colour (`--sh-degree 3`) | 0.9 GiB | 4.1 | 8.1 | 12.1 | – | – |
| `--sh-degree 1` | 0.6 GiB | 1.9 | 3.5 | 5.1 | 6.6 | 9.7 |

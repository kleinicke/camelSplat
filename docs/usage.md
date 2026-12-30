# Using camelSplat

`camelsplat train --help` lists the few options most runs need, and the others below them. This page says when to use
which. The numbers on nine scenes, on `--dropout` and on how many Gaussians fit are from [benchmarks.md](benchmarks.md);
the others are from smaller tests of ours, on a few scenes and mostly with one seed.

## From photos

Take 50 to 300 photos, walking around the thing or through the room, so that each shows more than half of what the one
before shows. Nothing should move, the light should stay the same, and blurred photos are better left out.

`camelsplat train my-photos` places the photos with COLMAP the first time (`pip install "camelsplat[poses]"`), which took
3 to 23 minutes for 125 to 311 photos of 1,200 to 1,600 pixels on the longer side, on 26 CPU threads (with
`SIMPLE_RADIAL`, see below). The scene is kept in
`my-photos/undistorted`, without lens distortion and at most 1600 pixels on the longer side: about 2 megapixels per
photo keep memory and training time low. Later runs reuse it, and say so if photos have come or gone since: delete
`my-photos/undistorted` to place all of them again.

For more control run `camelsplat poses my-photos --undistort` first; `camelsplat train my-photos` then trains on what it
made, `my-photos/undistorted`. `--matching sequential` is for the frames of a video. `--max-size 1600` scales the photos
down as `train` does; without it they keep their size. COLMAP needs texture: a bare wall gives it nothing to go by.

The scene stands upright: camelSplat finds out from the cameras which way is up and turns the world so that it is -y, as
viewers expect. If the photos do not tell, for example because all look the same way, the world stays as COLMAP made it.
A scene that comes with cameras is never turned.

There are no masks yet. A photo that is transparent in places is refused, because the file does not say whether those
parts are empty or unknown; a folder `masks` beside the photos is not used, and a warning says so.

A lens bends straight lines. Ten photos or more, all of one size, are taken as one camera, whose lens COLMAP describes
with four numbers (its `OPENCV` model); with fewer photos it uses one (`SIMPLE_RADIAL`). If the sizes differ, every photo
gets a camera of its own, with one number, however many there are. `--camera-model` of `camelsplat poses` sets another
model. It matters: on two scenes of ETH3D
(courtyard, delivery area; photos at 1600 pixels) the cameras scored 88 and 91 with four numbers, 63 and, depending on
the seed, 29 or 40 with one (AUC at 3 degrees, 100 is best).

Every eighth photo is held back to score the result; `--all-photos` trains on all of them.

## What the scores say

At the end each photo held back is compared with a render from its camera. PSNR (in dB) and SSIM (at most 1) say how
close the two are, higher is better; LPIPS (with `--lpips`) says how different they look to a network trained on human
judgement, lower is better. What is good depends on the scene: with the same settings the nine scenes of the benchmarks
lie between 22 and 33 dB. So compare two runs of one scene, not two scenes.

## How many Gaussians

The default strategy grows to `--budget` Gaussians, one million unless you say otherwise, and puts them where the images
still need them.

- `--budget 2000000` gives sharper detail (LPIPS 0.186 instead of 0.207, better in all nine scenes) for one and a half
  times the training time. PSNR stays about the same.
- With 3M and more, or with about 50 photos, add `--dropout 0.1`. It hides a random tenth of the Gaussians in every step, so
  that the scene does not fit single photos. 3M with it are 0.2 dB better than the default, for 1.9 times the time; with 50
  photos it gains 0.5 dB.
- With about 25 photos or fewer use `--dropout 0.3 --budget 300000`: +1.5 dB over the default with 24 and with 12
  photos, 0.6 dB more than `--dropout 0.1`, in half the time. That was measured with `--steps 10000` on small pictures
  (`images_8`, 390 to 650 pixels wide) and with cameras computed from all photos of the scene. With 24 photos the images
  are a little softer (LPIPS 0.267 instead of 0.237 with `--dropout 0.1`); with 50 they are clearly softer (0.225
  instead of 0.165) for 0.1 dB. No option makes up for missing photos: from 24 to 12 of them costs 4 dB.
- `--strategy classic` is the rule of the 3DGS paper, which finds its own number: 3.4M on average, 0.35 dB less than the
  default and twice its time. `--strategy mcmc` is 3DGS-MCMC, also to `--budget`: at 1M no better than the default and 1.5
  times slower; with as many Gaussians as `classic` it had the best PSNR of all, for more than three times the default's
  time. It is not for short runs: 1.2 dB behind the default on garden and on room after 7000 steps.
- `--resolution-schedule 4` starts with small images. With `--strategy classic` it saved 11 and 15 % of the time on two
  scenes, at no loss in PSNR; with the default strategy it saves next to nothing (2 and 6 % in runs of 7000 steps).

## Shorter runs

| mean of garden, bicycle, room, bonsai on an RTX 5060 Ti | training | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| `--steps 30000` (default) | 191 s | 29.59 | 0.879 | 0.180 |
| `--steps 15000` | 95 s | 29.25 | 0.874 | 0.189 |
| `--steps 7000` | 45 s | 28.72 | 0.864 | 0.203 |
| `--steps 3000` | 20 s | 27.83 | 0.846 | 0.228 |

A short run adjusts itself: the colours get their detail earlier, and the default strategy has placed all Gaussians by
the middle.

The result of a run is the mean of the Gaussians over its last twentieth, not the last step, which has followed one
photo. With the default strategy that is worth 0.2 dB; it changes nothing before the end, and `average=0` in Python turns
it off. Where a strategy still changes the set in that time, as `classic` does in runs under about 16,000 steps and `mcmc`
under about 26,000, the mean covers only the steps after the last change.

## Memory

Each million Gaussians adds 1 GiB to the peak of a run, or 0.4 GiB with `--sh-degree 1`, which costs 0.3 dB (garden and
room). A fifth of it is for the mean at the end, which goes to main memory if the GPU has no room for it. A run with 15M
fits on a 16 GB card (garden, 4,000 steps: 12.8 GiB). The photos are kept on the GPU as well, 0.3 to 1.2 GiB in the nine
scenes; `--images-on host` keeps them in main memory for 7 % more time (garden and room).

PyTorch holds somewhat more of the card than it uses; `result.json` has both, `peak_memory_gb` (in use) and
`peak_reserved_gb` (held). The command also sets PyTorch's allocator to `expandable_segments`, unless
`PYTORCH_CUDA_ALLOC_CONF` is set: it helps when a scene only just fits. In a script of your own do that before the first
CUDA call.

## Smaller files, and showing them to others

`camelsplat convert out/gaussians.ply garden.sog` writes a file for the web. Whoever gets it needs nothing installed:
they open the page of [SuperSplat](https://superspl.at/editor) and drag the file into it. It takes all three formats, and
uploads none. Send the `.sog`: it is the smallest and loses least. A `.spz` stands on its head in SuperSplat, because
the axes of that format are others; set its rotation about Z to 0 there. Garden and room, a million Gaussians:

| | size | PSNR lost | time on 4 CPU threads |
|---|---|---|---|
| `.ply` | 236 MiB | | |
| `.sog` (PlayCanvas) | 14 to 15 MiB | 0.15 dB | 35 s |
| `.spz` (Niantic) | 18 to 21 MiB | 0.5 to 0.6 dB | 5 s |

## Long and repeated runs

```bash
camelsplat train garden --images images_4 --checkpoint-every 5000 --resume   # goes on where it was stopped
camelsplat train garden --images images_4 --repeat 3                         # three seeds, mean and spread in summary.json
camelsplat scenes out garden stump --keep-going -- --images images_4         # one table; train options after the --
```

Ctrl-C keeps the state of a run only with `--checkpoint-every`. Once a run is finished, `--resume` leaves its result alone; without it the scene is trained again and the result
replaced. `camelsplat scenes` always keeps finished scenes, also when the options have changed: give it another output
folder then.

Two runs of one command differ a little, because sums on a GPU run in another order each time. `--deterministic` makes
them bit-identical, and slower.

## Exposure, cameras, aliasing

- `--appearance affine` learns a colour correction per photo, `bilateral` one that varies over the image. The held-out
  photos are scored without a correction, since none was learned for them: on photos that need none, PSNR falls by 0.1 dB
  with `affine` and by 0.8 dB with `bilateral`, while SSIM and LPIPS stay.
- `--pose-opt` refines the cameras during training; `out/cameras.json` then has the refined ones. To render the training
  photos again, take them from there: `scene.with_cameras("out/cameras.json")`. The held-out photos are scored with their
  cameras as they came.
- `--mip` adds the filters of Mip-Splatting, for scenes that are looked at from nearer or farther than the photos.

`--pose-opt`, `--mip` and `--sh-degree 0` run on the slower `cuda` tier; `camelsplat train` says which tier it uses.

## Three tiers

| | |
|---|---|
| `fused` | the whole training step in CUDA kernels, no autograd: the default on a GPU |
| `cuda` | CUDA kernels with autograd, for everything `fused` cannot do |
| `reference` | plain PyTorch, any device, slow: the readable definition of what the kernels compute |

`--backend auto` takes the first one that can do the run. On a GPU it never goes down to `reference` by itself: if the
kernels do not load, the run stops and says why.

## Kernels

They are in the package, compiled for the GPU generations from RTX 20 to RTX 50. On a newer one the driver compiles them
the first time, which takes a while.

After changing a kernel build it yourself, from a clone, with a CUDA toolkit; [CONTRIBUTING.md](../CONTRIBUTING.md) says
how.

## The viewer, also on another machine

`camelsplat view out/gaussians.ply` serves a page on port 8080 (`pip install "camelsplat[view]"`), which only the same
machine can open. It starts where the first photo was taken, and the slider `photo` goes to the others; they are in
`out/cameras.json`, so keep that file beside the scene. Without it the viewer guesses a place in the middle.

Drag to look around, or around an object if the photos were taken around one; drag with the right button to move
sideways; scroll to come closer. The keys W, A, S and D walk, Q and E go down and up. For a remote machine forward the port first: `ssh -L 8080:localhost:8080 ...`. `--host 0.0.0.0` opens
the page to everyone in the network, without a password.

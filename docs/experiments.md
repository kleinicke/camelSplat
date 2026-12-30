# Fourteen experiments

What people try with Gaussian splatting, each as the code it takes. An experiment is a function that returns the loss:
`cs.fit` calls it once per step with the run and one training photo, and `run.render` makes the picture.

*Backend* says what a training step runs on when you leave the choice to the library. `fused` does the whole step in
kernels. `cuda` is autograd over kernels: slower, and open to anything PyTorch can differentiate. A run changes from
`fused` to `cuda` by itself, once, at the first step that needs it, and logs why. In a loop of your own you pass
`backend="cuda"` instead.

A render has, per pixel, `image`, `alpha` and on request `depth` and `extras`; and per Gaussian `means2d` (the pixel it is
centred on), `depths` and `radii` (0: not in this view). A loss may use all of them but `radii`. `means2d` and `depths`
need `cuda`, and have a value only for the Gaussians in the view: take `out.depths[out.radii > 0]`. Do not write into any
of them (`image[~mask] = 0`): multiply by the mask, or `clone()` first.

From the third on, the examples begin with these lines:

```python
import torch
import camelsplat as cs

scene = cs.load_scene("garden", images="images_4")
train, test = scene.split()  # every 8th photo is held out
```

To try an idea without photos and without a GPU, take the small scene that is built in, twelve pictures of 48 pixels:
`from camelsplat.data.synthetic import synthetic_scene`, then `scene, _ = synthetic_scene()`. Without a GPU also write
`"cpu"` where an example says `"cuda"`, and leave `backend=` out in 10. A few hundred steps show whether something works.

## 1. From photos to a scene

```python
import camelsplat as cs

cs.save(cs.fit(cs.load_scene("my-photos")), "scene.ply")
```

or `camelsplat train my-photos --all-photos`. Backend: `fused`.

## 2. A new view of a trained scene

```python
import torch
import camelsplat as cs

view = cs.View.look_at(eye=(3, -1, 0), target=(0, 0, 0), up=(0, -1, 0), fov_y=60, width=1280, height=720)
with torch.no_grad():
    cs.save(cs.render(cs.load("scene.ply"), view).image, "view.png")
```

## 3. Another term in the loss

```python
def flatness(gaussians):  # on the Gaussians: discs, not balls
    size = gaussians.get("scales")
    return (size.amin(-1) / size.amax(-1)).mean()


def loss(run, view):
    out = run.render(view)
    solid = (out.alpha * (1 - out.alpha)).mean()  # on the picture: opaque or empty
    photo = cs.image_loss(out.image, view.image)
    return {"photo": photo, "flat": 0.05 * flatness(run.gaussians), "solid": 0.01 * solid}


g = cs.fit(train, loss=loss)
print(cs.evaluate(g, test))
```

Backend: `fused`; a term on the colours (`sh0`, `shN`) takes `cuda`. `get` returns what is rendered (lengths, opacities between 0 and 1), `run.gaussians.params` what is
stored. If you publish a term, publish `flatness` and not `loss`: terms can be added up, whole losses cannot.

## 4. Your own rule for adding and removing Gaussians

```python
def rule(run, limit=1_000_000, stop=15_000):
    if run.step > stop:
        return
    g, pull = run.gaussians, run.collect("absgrad")  # how the loss pulls at each Gaussian, from the first call on
    if run.step == stop:
        pull.stop()
    elif run.step >= 500 and run.step % 100 == 0:
        score = pull.mean() * pull.seen.sqrt() * g.get("scales").amax(-1)
        room = max(0, min(limit - len(g), len(g) // 10))
        cs.strategies.halve(g, score.topk(room).indices)  # two halves replace each one
        g.prune(g.get("opacities") < 0.005)
        pull.reset()


g = cs.fit(train, strategy=rule)
```

Backend: `fused`. A rule is called without gradients, before the first step and after every step but the last. The
optimiser and the sums of `collect` follow every change. `strategy=["budget", rule]` adds yours to a built-in one,
`cs.strategies.budget(500_000, focus=1.0)` changes the settings of one.

The same with a statistic and a split of your own: Gaussians are cut in two where the picture is wrong.

```python
def loss(run, view):
    out, g = run.render(view), run.gaussians
    with torch.no_grad():
        wrong = (out.image - view.image).abs().mean(-1)
        x, y = out.means2d.long().unbind(-1)  # the pixel each Gaussian is centred on
        miss = out.radii * wrong[y.clamp(0, view.height - 1), x.clamp(0, view.width - 1)]  # the large ones first
        now = {"miss": miss, "seen": 1.0}
        for name, value in now.items():
            g.buffers[name] = g.buffers.get(name, 0) + value * (out.radii > 0)
    return cs.image_loss(out.image, view.image)


def split(run, limit=1_000_000, stop=15_000):
    g, n = run.gaussians, len(run.gaussians)
    room = max(0, min(limit - n, n // 10))
    if run.step >= 500 and run.step % 100 == 0 and run.step <= stop and room:
        rows = (g.buffers["miss"] / g.buffers["seen"].clamp_min(1).sqrt()).topk(room).indices
        means, size = g.get("means")[rows], g.get("scales")[rows]
        shift = size * torch.randn(room, 3, generator=run.rng).to(size)
        after = torch.arange(n + room, device=g.device)
        g.remap(torch.cat([after[:n], rows]), fresh=after >= n)  # the set as it was, and copies of the chosen rows
        both = torch.cat([rows, after[n:]])
        g.set("means", torch.cat([means + shift, means - shift]), both)
        g.set("scales", (size / 1.6).repeat(2, 1), both)
        for name in ("miss", "seen"):
            g.buffers[name].zero_()


g = cs.fit(train, loss=loss, strategy=split)
```

Backend: `fused`. What you put into `g.buffers`, one row per Gaussian, follows `remap` and `prune`; rows that are `fresh`
start at zero. `run.state` is a dict for what else a rule has to remember (numbers, strings, tensors, and lists or dicts of them), `run.rng` the random numbers of the run: a
checkpoint holds all three.

How much each Gaussian adds to a picture, for a rule that removes what nobody sees, is the gradient of a column of ones:

```python
def share(g, view):
    ones = torch.ones(len(g), 1, device=g.device, requires_grad=True)
    with torch.enable_grad():  # a rule is called without
        drawn = cs.render(g, view, extras={"share": ones}).extras["share"].sum()
    return torch.autograd.grad(drawn, ones)[0][:, 0]  # the sum of its weights over all pixels


print(share(g, test[0]).topk(5))
```

## 5. Features that are learned with the scene

One map with 16 channels per photo teaches 16 numbers per Gaussian.

```python
maps = torch.load("features.pt")  # {name of the photo: [height, width, 16]}


def loss(run, view):
    out = run.render(view, extras={"feature": run.gaussians.get("feature")})
    miss = (out.extras["feature"] - maps[view.name].to(out.alpha)).abs().mean()
    return {"photo": cs.image_loss(out.image, view.image), "feature": 0.1 * miss}


g = cs.from_points(train.points, train.point_colors)
g.add("feature", torch.zeros(len(g), 16), lr=2.5e-3)
g = cs.fit(train, gaussians=g, loss=loss)
torch.save(g.get("feature").detach().cpu(), "trained_features.pt")  # a .ply holds the usual attributes only
```

Backend: `cuda`, as for every attribute that is added; a pass draws eight channels, so colour and features take three.
Keep your data by the name of the photo: names stay the same through `split`, positions do not.

## 6. A depth map per photo, with a weight that falls

```python
depths = torch.load("depths.pt")  # {name of the photo: [height, width]}, 0 where unknown


def loss(run, view):
    out = run.render(view, depth=True)
    measured, solid = depths[view.name].to(out.alpha), out.alpha.clamp_min(1e-6)
    known = (measured > 0) & (out.alpha > 0.5)
    miss = ((out.depth / solid - measured).abs() * known).sum() / known.sum().clamp_min(1)
    return {"photo": cs.image_loss(out.image, view.image), "depth": 0.5 * 0.01 ** (run.step / run.steps) * miss}


g = cs.fit(train, loss=loss)
```

Backend: `fused`, as long as depth and `extras` have no more than five values per Gaussian together, and none of them is a
colour or an added attribute that should learn from it.

## 7. Cameras that are a little off, photos with other colours

The common corrections are built in: `cs.fit(train, pose_opt=True, appearance="affine")`; a loss of your own then
compares `run.corrected(out.image, view)` with the photo. Written by hand, with a small network for the colours:

```python
device = "cuda"
pose = {name: torch.zeros(6, device=device, requires_grad=True) for name in train.names}
code = {name: torch.zeros(16, device=device, requires_grad=True) for name in train.names}
net = torch.nn.Sequential(torch.nn.Linear(19, 32), torch.nn.ReLU(), torch.nn.Linear(32, 3)).to(device)
torch.nn.init.zeros_(net[2].weight)  # starts as "no change"
torch.nn.init.zeros_(net[2].bias)
cameras = torch.optim.Adam(pose.values(), lr=1e-4)
colours = torch.optim.Adam([*code.values(), *net.parameters()], lr=1e-3)


def loss(run, view):
    xi, look = pose[view.name], code[view.name]
    if run.step >= 500:
        view = view.moved(xi)  # a small rigid motion, differentiable
    image = run.render(view).image
    change = net(torch.cat([image, look.expand(*image.shape[:2], 16)], dim=-1))
    return cs.image_loss(image + change, view.image) + change.square().mean() + 1e-3 * xi.square().sum()


g = cs.fit(train, loss=loss, learn=[cameras, colours])
refined = [view.moved(pose[view.name].detach().cpu()).viewmat for view in train]
```

Backend: `cuda`, from step 500 on, for the cameras; the network alone stays on `fused`. The term `change.square()` keeps
the correction small. Without it the Gaussians and the network share the colours in any proportion, and a new view, which
is drawn without the network, has the wrong ones: more than 3 dB worse on garden after 7000 steps.

## 8. Another image loss, another learning rate

```python
def loss(run, view):  # Charbonnier
    return ((run.render(view).image - view.image).square() + 1e-6).sqrt().mean()


def finer(run):  # a rule, called before every step
    for group in run.optimizer.param_groups:
        if group["name"] == "scales":
            group["lr"] = 5e-3 * 0.1 ** (run.step / run.steps)


g = cs.fit(train, loss=loss, strategy=["budget", finer])
```

Backend: `fused`. Change the rate of the colours (`sh0`, `shN`) in stairs and not at every step: `fused` postpones their
updates, and every change makes it catch up. The run sets the rate of `means` itself, unless it is 0: a
rate of 0 holds an attribute still, `requires_grad_(False)` is refused. Another optimiser than Adam for
one attribute is not possible yet.

## 9. A moving scene

A network moves the Gaussians for the time of a photo; the tensors it returns are drawn instead of the stored ones.

```python
times = {name: i / (len(scene) - 1) for i, name in enumerate(scene.names)}
net = torch.nn.Sequential(torch.nn.Linear(4, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)).to("cuda")
torch.nn.init.zeros_(net[2].weight)  # starts as "no change"
torch.nn.init.zeros_(net[2].bias)


def moved(g, name):
    x = g.get("means")
    move, turn, grow = net(torch.cat([x.detach(), torch.full_like(x[:, :1], times[name])], -1)).split([3, 4, 3], -1)
    return {"means": x + move, "quats": g.get("quats") + turn, "scales": g.get("scales") * grow.exp()}


def loss(run, view):
    out = run.render(view, **moved(run.gaussians, view.name))
    return cs.image_loss(out.image, view.image)


g = cs.fit(train, loss=loss, learn=torch.optim.Adam(net.parameters(), lr=1e-4))
print(cs.evaluate(lambda view: cs.render(g, view, **moved(g, view.name)).image, test))
```

Backend: `cuda`. Where nothing moves the network only costs quality: about 1 dB on garden after 7000 steps.

## 10. Your own loop, your own data, several views per step

```python
import random

data = torch.load("mine.pt")  # viewmats, Ks, images [V, H, W, 3] in [0, 1], points, colors
height, width = data["images"].shape[1:3]
cameras = zip(data["viewmats"], data["Ks"], data["images"].to("cuda"))
views = [cs.View(viewmat, K, width, height, image) for viewmat, K, image in cameras]

g = cs.from_points(data["points"], data["colors"])
run = cs.Run(gaussians=g, extent=5.0, steps=10_000, budget=500_000, backend="cuda")
for _ in range(run.steps):
    losses = [cs.image_loss(run.render(view).image, view.image) for view in random.choices(views, k=4)]
    run.update(sum(losses) / 4)  # the mean: the rules measure per view
cs.save(run.gaussians, "mine.ply")
```

Backend: `cuda`; with one view per step and without `backend=` this loop runs on `fused`. With a scene, `for view in
run.views():` hands out its photos. To see or clip the gradients, call `loss.backward()` yourself and then
`run.update()` (not on `fused`). `run.save` and `run.load` write and read a checkpoint.

## 11. Another opacity, colours from a network

```python
net = torch.nn.Sequential(torch.nn.Linear(19, 64), torch.nn.ReLU(), torch.nn.Linear(64, 3)).to("cuda")


def looks(g, view):
    ray = torch.nn.functional.normalize(g.get("means").detach() - view.center.to(g.device), dim=-1)
    raw = g.params["opacities"] + (g.get("tilt") * ray).sum(-1)  # depends on where it is seen from
    return {"opacities": 1 - torch.exp(-raw.exp()), "colors": net(torch.cat([g.get("code"), ray], -1)).sigmoid()}


def loss(run, view):
    return cs.image_loss(run.render(view, **looks(run.gaussians, view)).image, view.image)


g = cs.from_points(train.points, train.point_colors, sh_degree=0)  # no spherical harmonics to carry along
g.add("tilt", torch.zeros(len(g), 3), lr=1e-3)
g.add("code", 0.01 * torch.randn(len(g), 16), lr=2.5e-3)
g = cs.fit(train, gaussians=g, loss=loss, learn=torch.optim.Adam(net.parameters(), lr=1e-3))
print(cs.evaluate(lambda view: cs.render(g, view, **looks(g, view)).image, test))
```

Backend: `cuda`. The built-in rules go on reading `opacities` through the usual sigmoid; for an activation that is far
from it, write a rule of your own (4).

`colors` are finished colours. To change the stored ones, for example by a brightness per Gaussian, evaluate their
spherical harmonics first; `run.config.active_sh_degree(run.step)` is the degree that a step trains.

```python
from camelsplat.ops.reference import sh_to_color


def brighter(g, view, degree=3):
    seen_from = g.get("means") - view.center.to(g.device)
    return sh_to_color(degree, seen_from, torch.cat([g.get("sh0"), g.get("shN")], dim=1)) * g.get("gain").exp()


def loss(run, view):
    return cs.image_loss(run.render(view, colors=brighter(run.gaussians, view)).image, view.image)


g = cs.from_points(train.points, train.point_colors)
g.add("gain", torch.zeros(len(g), 1), lr=1e-3)
g = cs.fit(train, gaussians=g, loss=loss)
```

## 12. Another kernel

A clone has its own environment, so the installed library stays as it is. Edit
`src/camelsplat/kernels/splat/raster.cu` in it, then build and test as [CONTRIBUTING.md](../CONTRIBUTING.md) describes:

```bash
uv run python tools/build_kernels.py splat --targets sm_120    # your card's architecture only
export CAMELSPLAT_KERNEL_PATH=$PWD/build/kernels
uv run pytest -m gpu
uv run camelsplat train ../garden --images images_4
```

## 13. Two variants, several scenes, several seeds

```bash
camelsplat scenes runs/plain garden bicycle stump --repeat 3 -- --images images_4
camelsplat scenes runs/flat  garden bicycle stump --repeat 3 -- --images images_4 --recipe flat.py:flat
```

Each writes `table.md` with mean and spread of every score, the number of Gaussians, time and memory. A queue that was
stopped goes on with the same command.

## 14. An experiment as one file

```python
# flat.py
import camelsplat as cs


def flatness(gaussians):
    size = gaussians.get("scales")
    return (size.amin(-1) / size.amax(-1)).mean()


def flat(scene, weight=0.05, **settings):
    def loss(run, view):
        image = run.corrected(run.render(view).image, view)
        return {"photo": cs.image_loss(image, view.image), "flat": weight * flatness(run.gaussians)}

    return cs.fit(scene, loss=loss, **settings)
```

```bash
camelsplat train garden --images images_4 --recipe "flat.py:flat(weight=0.1)"
camelsplat train garden --images images_4 --recipe my_package:flat --budget 500000
```

A recipe trains by itself, so `--checkpoint-every` and `--resume` cannot be used with it. For checkpoints, replace
`cs.fit` by `run = cs.Run(scene, **settings)`, then `run.load("flat.pt")` if that file is there, and
`run.train(loss, progress=keep)`, where `keep(run)` calls `run.save("flat.pt")` every 5,000 steps. Return `run.gaussians`.

Backend: `fused`. A recipe gets the options that were typed and returns the Gaussians; if there is more to them, as in 9
and 11, it returns `(gaussians, draw)` with `draw(view) -> image`, and the command scores that. The same as a script
that compares both: [examples/custom_loss](../examples/custom_loss/README.md).

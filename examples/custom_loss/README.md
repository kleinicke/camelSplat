# A loss term of your own

`flatten.py` adds a term to the loss without changing the library: it pushes every Gaussian towards a flat disc. It
trains the built-in synthetic scene twice, with and without the term, and prints what changed.

```bash
python examples/custom_loss/flatten.py
```

No data and no GPU are needed. It prints

```
                 flatness    PSNR    SSIM
baseline            0.552   24.61   0.819
with flatness       0.201   23.94   0.785
flatness 0.552 -> 0.201 (-64%) in 25 s
```

`flatness` is the mean ratio of a Gaussian's shortest to its longest axis (1: a ball, 0: a flat disc). The term makes
the Gaussians about a third as thick, and costs 0.7 dB on the held-out views at this weight: a number to tune with
`--weight`, which is the point of having the before and after side by side.

## How it works

The term is a function of the Gaussians, and the recipe is a function that calls `camelsplat.fit` with it:

```python
def flatness(gaussians):
    scales = gaussians.get("scales")
    return (scales.amin(dim=-1) / scales.amax(dim=-1)).mean()


def flat(scene, *, weight=0.05, **settings):
    def loss(run, view):
        image = run.corrected(run.render(view).image, view)
        return {"image": cs.image_loss(image, view.image), "flat": weight * flatness(run.gaussians)}

    return cs.fit(scene, loss=loss, **settings)
```

- `loss(run, view)` is called once per step with one training photo and returns a number, or named terms that are added
  up. Multiply by your weight yourself.
- `get("scales")` returns lengths; `gaussians.params` holds the stored values that the optimiser sees. A term may use
  either, and everything that `run.render` returns.
- `run.corrected` matters only with `--appearance`, which learns the colours of each photo; without it the image stays as
  it is.
- To log a term, read `run.losses` in `progress=`, a function that `fit` calls with the run after every step.

The `train` command takes the recipe for a real scene, and scores the result as any other:

```bash
camelsplat train garden --images images_4 --recipe "examples/custom_loss/flatten.py:flat(weight=0.05)"
```

More of this kind, from depth maps to moving scenes: [docs/experiments.md](../../docs/experiments.md).

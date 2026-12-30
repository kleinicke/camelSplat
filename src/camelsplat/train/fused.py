"""The fused tier: one training step of vanilla 3DGS as a fixed sequence of kernels, without autograd.

The composable tier (`camelsplat.ops.cuda`) pays for generality: an autograd graph, one gradient tensor per
attribute and a separate Adam pass over all of them. Here the same mathematics runs as

    project (with activations) -> SH colours -> tile lists -> rasterise       (`forward`)
    rasterise backward -> SH backward + Adam -> projection backward + Adam    (`backward`)

where the last two kernels write the parameters directly. In between the caller takes a loss of what was rendered,
whose gradients `backward` finds in the render and in the parameters. Adam of the SH coefficients is lazy: a Gaussian
that is not visible has a zero gradient, so its update is a pure function of its moments and can be replayed later, in
one go, when the Gaussian is seen again. `FusedStep.sync` replays what is outstanding for all rows; it runs by itself
before the set of Gaussians changes and before a colour is read from it.

The state lives where the other tiers keep it (`Gaussians.params`, the state of its Adam), so densification, checkpoints
and a change of tier work unchanged.

What the tier fixes: the 3DGS schema, float32, three colour channels and Adam. The loss is free, as far as it can be
told by gradients of the image, of the accumulated opacity, of depth and up to five further values per Gaussian that are
blended in the same pass, and of each geometry attribute. A term on the SH coefficients belongs in the composable tier
(`backend="cuda"`).
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from camelsplat.ops import cuda
from camelsplat.ops.reference import RenderOutput

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import Tensor

    from camelsplat.scene.gaussians import Gaussians

Hyper = tuple[float, float, float, float]  # lr, beta1, beta2, eps

_ACTIVATIONS = {
    "means": "identity",
    "scales": "exp",
    "quats": "identity",
    "opacities": "sigmoid",
    "sh0": "identity",
    "shN": "identity",
}
_SH = ("sh0", "shN")
GEOMETRY = ("means", "quats", "scales", "opacities")
_NEAR, _FAR, _EPS2D = 0.01, 1e10, 0.3
# Rows of Gaussians per block of the lazy SH kernels (three threads per row), as the kernels were tuned.
_SH_FWD_ROWS = 84
_SH_BWD_ROWS = 40
# Replay the outstanding lazy SH steps of all rows this often. A Gaussian unseen for n steps costs its next forward
# a loop of n Adam steps; without a bound, n grows once densification (which syncs) stops, and at 30k steps the SH
# forward took six times as long.
_SYNC_EVERY = 100
# Adam's moments are kept in 16 bits: the kernels round them up or down at random in proportion to the distance, so that
# nothing is lost on average. On four scenes of 30,000 steps: the same quality, 15 % less memory, 2 % less time. The
# tests that compare single steps exactly set 32 bits.
MOMENTS = torch.bfloat16


class NeedsCuda(NotImplementedError):  # noqa: N818 - says what it is about
    """The step cannot be taken by the fused tier; `fit` changes the tier and repeats the loss."""

    def __init__(self, what: str) -> None:
        """`what` completes "the fused tier cannot train with ..."."""
        super().__init__(
            f'the fused tier cannot train with {what}: build the run with backend="cuda". (A render that is only '
            "looked at belongs under torch.no_grad().)"
        )
        self.what = what


def lazy_tables(sh0: Hyper, shN: Hyper, size: int) -> Tensor:
    """Adam's bias-corrected step size and second-moment correction per step, for the lazy SH kernels.

    Returns `[4, size]` float32, indexed by the one-based step `s`: `lr / (1 - beta1^s)` and `sqrt(1 - beta2^s)`
    for `sh0`, then the same for `shN`. Column 0 (no step) is zero.
    """
    s = torch.arange(size, dtype=torch.float64)
    rows = []
    for lr, beta1, beta2, _ in (sh0, shN):
        rows += [lr / (1.0 - beta1**s), torch.sqrt(1.0 - beta2**s)]
    tables = torch.stack(rows)
    tables[:, 0] = 0.0
    return tables.to(torch.float32)


def _bits(moment: Tensor) -> str:
    return "bf16" if moment.dtype == torch.bfloat16 else "f32"


@dataclass
class _Pass:
    """What the forward half leaves for the backward half."""

    viewmat: Tensor
    K: Tensor
    width: int
    height: int
    degree: int
    background: Tensor | None
    radii: Tensor
    means2d: Tensor
    conics: Tensor
    colors: Tensor
    opacities: Tensor
    logits: Tensor | None
    offsets: Tensor
    flatten_ids: Tensor
    alpha: Tensor
    last_ids: Tensor
    extras: dict[str, Tensor]  # as they were given, with their graph


class FusedStep:
    """Forward, loss, backward and Adam of one view, on the parameters of a `Gaussians` set.

    Attributes:
        optimizer: The Adam optimiser: the source of the hyperparameters and the owner of the moments.
        step: Number of optimiser steps taken.
        synced: Up to which step every SH coefficient has taken its updates.
        moments: The type in which Adam's moments are kept.
    """

    def __init__(self, gaussians: Gaussians, optimizer: torch.optim.Adam, *, exact: bool = False) -> None:
        """Attach to a set and its optimiser (from `Gaussians.optimizer`); creates missing Adam state.

        With 16 bits every `sync` rounds the moments once more, so that a look at the colours changes the run a little.
        `exact` keeps them in 32.
        """
        self.moments = torch.float32 if exact else MOMENTS
        found = {a.name: a.activation for a in gaussians.schema if a.name in _ACTIVATIONS}
        if found != _ACTIVATIONS:  # further attributes stay as they are
            msg = f'the fused tier trains the attributes of 3DGS only (got {found}); use backend="cuda"'
            raise ValueError(msg)
        for name, param in gaussians.params.raw.items():
            if param.dtype != torch.float32:
                msg = f"the fused tier needs float32 parameters, {name} is {param.dtype}"
                raise TypeError(msg)
        if gaussians.params.raw["shN"].shape[1] == 0:
            msg = 'the fused tier needs SH degree 1 or higher; use backend="cuda" for constant colours'
            raise ValueError(msg)
        # Weak: the set holds this object, so that updates still to be made are not lost when only the set is kept. Held
        # both ways, the memory of a finished run would stay taken until Python looks for such circles.
        self._set, self._raw = weakref.ref(gaussians), gaussians.params.raw
        self.optimizer = optimizer
        for param in gaussians.params.raw.values():
            state = optimizer.state[param]
            if not state:
                state["step"] = torch.tensor(0.0)
                state["exp_avg"] = torch.zeros_like(param.data, dtype=self.moments)
                state["exp_avg_sq"] = torch.zeros_like(param.data, dtype=self.moments)
        self.step = int(optimizer.state[gaussians.params.raw["means"]]["step"])
        self._last: Tensor | None = None  # per Gaussian: the last step its SH coefficients have taken
        self._tables: Tensor | None = None
        self._sh_hyper: tuple[Hyper, Hyper] | None = None
        self.synced = self.step
        gaussians.on_change.append(self._on_change)
        gaussians.params.settle = self._settle

    # ------------------------------------------------------------------------------------------ state

    @property
    def gaussians(self) -> Gaussians:
        """The set being optimised."""
        gaussians = self._set()
        if gaussians is None:
            msg = "the set of Gaussians that was trained does not exist any more"
            raise RuntimeError(msg)
        return gaussians

    def _hyper(self, name: str) -> Hyper:
        group = next(g for g in self.optimizer.param_groups if g["name"] == name)
        return (float(group["lr"]), float(group["betas"][0]), float(group["betas"][1]), float(group["eps"]))

    def _moments(self, name: str) -> tuple[Tensor, Tensor, Tensor]:
        param = self._raw[name]
        state = self.optimizer.state[param]
        for key in ("exp_avg", "exp_avg_sq"):  # a checkpoint and the other tiers have them in 32 bits
            state[key] = state[key].to(self.moments)
        return param.data, state["exp_avg"], state["exp_avg_sq"]

    def _adam_block(self, name: str, step: int, extra: Tensor | None = None, own: Tensor | None = None) -> tuple:
        """One parameter's arguments of `cs_projection_geometry_adam`; `own` values are updated instead of the set's."""
        param, m, v = self._moments(name)
        param = param if own is None else own
        lr, beta1, beta2, eps = self._hyper(name)
        step_size, correction = lr / (1.0 - beta1**step), math.sqrt(1.0 - beta2**step)
        # p, m, v, bf16, sr_key, g2, beta1, beta2, eps, step_size, bc2_sqrt, skip
        half, key = int(m.dtype == torch.bfloat16), 256 * (4 * step + GEOMETRY.index(name))  # of the random rounding
        return (param, m, v, half, key, extra, beta1, beta2, eps, step_size, correction, 0)

    def _ensure_tables(self, step: int) -> tuple[Tensor, tuple[Hyper, Hyper]]:
        hyper = (self._hyper("sh0"), self._hyper("shN"))
        if self._sh_hyper is not None and hyper != self._sh_hyper:
            self.sync()  # outstanding steps were taken with the old hyperparameters
            self._tables = None
        if self._tables is None or self._tables.shape[1] <= step:
            self._tables = lazy_tables(*hyper, max(1024, 2 * (step + 1))).to(self._raw["sh0"].device)
        self._sh_hyper = hyper
        return self._tables, hyper

    @torch.no_grad()
    def sync(self) -> None:
        """Apply the outstanding lazy Adam steps, so that every SH coefficient is at step `step`."""
        if self._last is None or self._tables is None or self._sh_hyper is None or self.step == 0:
            return
        for i, name in enumerate(_SH):
            param, m, v = self._moments(name)
            per_row = param[0].numel()
            _, beta1, beta2, eps = self._sh_hyper[i]
            tables = (self._tables[2 * i], self._tables[2 * i + 1])
            salt = 4 if name == "sh0" else 6  # random stream for rounding 16-bit moments; the step itself uses 0 to 3
            args = (param.numel(), per_row, param, m, v, salt, self._last, self.step, *tables, beta1, beta2, eps, 0.0)
            cuda.launch(f"cs_sh_lazy_catchup_{_bits(m)}", param.device, cuda.blocks(param.numel()), 256, args)
        self._last.fill_(self.step)
        self.synced = self.step

    def _settle(self) -> None:
        """Before `sh0` or `shN` is read from the set."""
        if self.synced != self.step:
            self.sync()

    def detach(self) -> None:
        """Bring the set up to date and leave it; the optimiser can go on with it from here."""
        self.sync()
        for state in self.optimizer.state.values():  # an attribute that was added since has none
            state.update({key: state[key].float() for key in ("exp_avg", "exp_avg_sq")})
        self.gaussians.on_change.remove(self._on_change)
        self.gaussians.params.settle = None

    def _on_change(self, name: str | None) -> None:
        """Before `Gaussians.remap` (`name` is None) or `Gaussians.assign` of attribute `name`."""
        if name is None:
            self.sync()
            self._last = None  # rows move: rebuilt, all at the current step
        elif name in _SH:
            self.sync()

    # ---------------------------------------------------------------------------------------- forward

    @torch.inference_mode(mode=False)  # a look under inference_mode must not leave such tensors in the step
    @torch.no_grad()
    def forward(  # noqa: PLR0915 - one launch sequence, kept in the order it runs
        self,
        viewmat: Tensor,
        K: Tensor,
        width: int,
        height: int,
        *,
        sh_degree: int,
        background: Tensor | None,
        logits: Tensor | None = None,
        depth: bool = False,
        extras: Mapping[str, Tensor] | None = None,
    ) -> RenderOutput:
        """Render a view as the step about to be taken sees it; changes nothing.

        The output is detached. Its `means2d` and `depths` are defined for visible Gaussians only (`radii > 0`).
        `logits` `[N]` are drawn, and updated by `backward`, in place of the stored opacities. `depth` and `extras`
        (values per Gaussian `[N, E]`) are blended in the pass of the colour, which has room for five values.
        """
        g, extras = self.gaussians, dict(extras or {})
        n, device = len(g), g.device
        if n == 0:
            msg = "no Gaussians left to train"
            raise ValueError(msg)
        viewmat, K = cuda._f32("viewmat", viewmat, 4, 4), cuda._f32("K", K, 3, 3)  # noqa: SLF001
        if background is not None:
            background = cuda._f32("background", background, 3)  # noqa: SLF001
        params = {k: v.data for k, v in g.params.raw.items()}
        means = params["means"]
        if self.step % _SYNC_EVERY == 0:
            self.sync()
        step = self.step + 1
        tables, (hyper0, hyperN) = self._ensure_tables(step)
        if self._last is None or len(self._last) != n:
            self._last = torch.full((n,), self.step, dtype=torch.int32, device=device)
        tile_w, tile_h = cuda.blocks(width, cuda.TILE_SIZE), cuda.blocks(height, cuda.TILE_SIZE)
        n_tiles = tile_w * tile_h

        radii = torch.empty((n, 2), dtype=torch.int32, device=device)
        means2d, depths, conics = means.new_empty((n, 2)), means.new_empty(n), means.new_empty((n, 3))
        opacities = means.new_empty(n)
        counts = torch.empty(n, dtype=torch.int32, device=device)
        camera = (viewmat, K, width, height, _EPS2D, _NEAR, _FAR)
        outs = (radii, means2d, depths, conics, opacities, cuda.TILE_SIZE, tile_w, tile_h, counts)
        raw = (means, params["quats"], params["scales"], params["opacities"] if logits is None else logits)
        cuda.launch("cs_projection_act_fwd", device, cuda.blocks(n), 256, (n, *raw, *camera, *outs))

        visible = radii[:, 0] > 0
        sh0, m0, v0 = self._moments("sh0")
        shN, mN, vN = self._moments("shN")
        k = shN.shape[1]
        degree = min(sh_degree, math.isqrt(k + 1) - 1)
        colors = means.new_empty((n, 3))
        lazy = (self._last, step, tables[0], tables[1], *hyper0[1:], tables[2], tables[3], *hyperN[1:], 0.0)
        args = (1, n, k, 3, _SH_FWD_ROWS, means, viewmat, visible, sh0, m0, v0, shN, mN, vN, *lazy, colors)
        smem = _SH_FWD_ROWS * k * 3 * 4 + 2 * _SH_FWD_ROWS * 4
        name = f"cs_sh_colors_lazy_fwd_d{degree}_{_bits(mN)}"

        def sh_colors() -> None:  # after the sync of the tile sort, so the GPU has work while the host queues the sort
            cuda.launch(name, device, cuda.blocks(n, _SH_FWD_ROWS), _SH_FWD_ROWS * 3, args, smem)

        offsets = torch.empty(n_tiles, dtype=torch.int64, device=device)
        flatten_ids = cuda.tile_lists(
            (n, means2d, radii, depths, conics, opacities), counts, tile_w, tile_h, offsets, after_sync=sh_colors
        )
        n_isects = flatten_ids.shape[0]

        values = [colors, *([depths[:, None]] if depth else [])]
        values += [cuda._f32(name, value.detach(), n, -1) for name, value in extras.items()]  # noqa: SLF001
        sizes = [value.shape[1] for value in values]
        channels = cuda.raster_width(sum(sizes))
        if len(values) > 1:
            colors = torch.nn.functional.pad(torch.cat(values, dim=-1), (0, channels - sum(sizes)))
            background = None if background is None else torch.nn.functional.pad(background, (0, channels - 3))
        image = means.new_empty((height, width, channels))
        alpha = means.new_empty((height, width, 1))
        last_ids = torch.empty((height, width), dtype=torch.int32, device=device)
        scene = (means2d, conics, colors, opacities, background, None, width, height, tile_w, tile_h)
        args = (n, n_isects, *scene, offsets, flatten_ids, image, alpha, last_ids)
        threads, smem = cuda._RASTER_FWD_THREADS, cuda._RASTER_FWD_SMEM  # noqa: SLF001
        cuda.launch(f"cs_raster_fwd_c{channels}_t16", device, n_tiles, threads, args, smem)

        tape = _Pass(
            viewmat, K, width, height, degree, background, radii, means2d, conics, colors, opacities, logits,
            offsets, flatten_ids, alpha, last_ids, extras,
        )  # fmt: skip
        parts = image[..., : sum(sizes)].split(sizes, dim=-1)
        return RenderOutput(
            image=parts[0],
            alpha=alpha[..., 0],
            depth=parts[1][..., 0] if depth else None,
            extras=dict(zip(extras, parts[2 if depth else 1 :], strict=True)),
            means2d=means2d,
            radii=radii.amax(dim=-1).to(torch.int64),
            depths=depths,
            max_weight=None,
            contribution=None,
            tape=tape,
        )

    # --------------------------------------------------------------------------------------- backward

    def _stored_gradients(self) -> dict[str, Tensor]:
        """What the loss left in the stored parameters."""
        raw = self._raw
        found = {name: p.grad for name, p in raw.items() if p.grad is not None}
        for name in [name for name in found if name not in GEOMETRY]:
            if bool(found.pop(name).any()):  # it is zero, for example, for a term on the depth of another render
                what = f"a gradient on {name}"
                raise NeedsCuda(what)
        return {name: cuda._f32(name, grad, *raw[name].shape) for name, grad in found.items()}  # noqa: SLF001

    @staticmethod
    def _pixel_gradient(out: RenderOutput, channels: int) -> Tensor:
        """What the loss left in the image, and in depth and extras if the pass had them, `[H, W, C]`."""
        if channels == 3:  # noqa: PLR2004 - the image alone
            return torch.zeros_like(out.image) if out.image.grad is None else out.image.grad.contiguous()
        parts = [out.image, *([] if out.depth is None else [out.depth[..., None]]), *out.extras.values()]
        leaves = [out.image, *([] if out.depth is None else [out.depth]), *out.extras.values()]
        v, at = out.image.new_zeros((*out.alpha.shape, channels)), 0
        for part, leaf in zip(parts, leaves, strict=True):
            size = part.shape[-1]
            if leaf.grad is not None:
                v[..., at : at + size] = leaf.grad.reshape(part.shape)
            at += size
        return v

    @staticmethod
    def extras_with_graph(out: RenderOutput) -> bool:
        """Whether `backward` will go through the graph that extras of this render were computed with."""
        return isinstance(out.tape, _Pass) and any(value.requires_grad for value in out.tape.extras.values())

    @staticmethod
    def _through_extras(extras: Mapping[str, Tensor], grads: Tensor) -> None:
        """Hand the gradients of the extras, side by side in `grads`, on to whatever they were computed from."""
        values, parts, at = [], [], 0
        for value in extras.values():
            if value.requires_grad:
                values.append(value)
                parts.append(grads[:, at : at + value.shape[1]].contiguous())
            at += value.shape[1]
        if values:
            torch.autograd.backward(values, parts)

    @staticmethod
    def _absolute_statistics(
        stats: tuple[Tensor, Tensor], v_abs: Tensor, radii: Tensor, width: int, height: int
    ) -> None:
        """Add the AbsGS statistic (the Adam kernel's own is the norm of the summed gradient)."""
        visible = radii[:, 0] > 0
        half = v_abs.new_tensor([width / 2, height / 2])
        stats[0].add_(torch.where(visible, (v_abs * half).norm(dim=-1), 0.0))
        stats[1].add_(visible)

    @torch.no_grad()
    def backward(  # noqa: PLR0915 - one launch sequence, kept in the order it runs
        self, out: RenderOutput, *, stats: Mapping[str, tuple[Tensor, Tensor]] | None = None
    ) -> None:
        """Take the optimiser step for a render of `forward`.

        The gradients of the loss are read from where `loss.backward()` left them: from `image`, `alpha`, `depth` and
        `extras` of the render, and from the stored parameters. Those of the extras go on through the graph they were
        computed with, which therefore has to be there still.

        Args:
            out: The render, made since the last step.
            stats: Densification statistics to add to, a sum and a count `[N]` float32 each. For every visible Gaussian
                the count goes up by one and the sum by the norm of its screen-space gradient in normalised device
                coordinates: under `"grad"` of the gradient, under `"absgrad"` of the per-pixel absolute one (AbsGS).

        Raises:
            NeedsCuda: There is a gradient for an attribute for which the kernels take none. Nothing has changed yet.
        """
        fwd, stats = out.tape, stats or {}
        g = self.gaussians
        n, device = len(g), g.device
        if not isinstance(fwd, _Pass) or len(fwd.radii) != n:
            msg = "backward() needs a render that forward() made since the set last changed"
            raise RuntimeError(msg)
        absgrad = "absgrad" in stats
        step = self.step + 1
        tables, (hyper0, hyperN) = self._ensure_tables(step)
        width, height = fwd.width, fwd.height
        tile_w, tile_h = cuda.blocks(width, cuda.TILE_SIZE), cuda.blocks(height, cuda.TILE_SIZE)

        channels = fwd.colors.shape[1]
        stride = channels + (8 if absgrad else 6)  # of the packed gradient of a Gaussian, see `cuda.raster_backward`
        n_isects = fwd.flatten_ids.shape[0]
        if n_isects:
            scene = (fwd.means2d, fwd.conics, fwd.colors, fwd.opacities, fwd.background, None)
            size = (width, height, tile_w, tile_h)
            v_pixels = self._pixel_gradient(out, channels)
            v_alpha = torch.zeros_like(fwd.alpha) if out.alpha.grad is None else out.alpha.grad.contiguous()[..., None]
            state = (fwd.offsets, fwd.flatten_ids, fwd.alpha, fwd.last_ids, v_pixels, v_alpha)
            head = (n_isects, *scene, *size, *state)
            grads = cuda.raster_backward(channels, absgrad, n, device, tile_w * tile_h, head)
        else:
            grads = fwd.means2d.new_zeros((n, stride))
        v_colors, v_conics, v_means2d = grads, grads[:, channels:], grads[:, channels + 3 :]
        v_opacities = grads[:, stride - 1 :]
        v_depths = None if out.depth is None else grads[:, 3].contiguous()
        self._through_extras(fwd.extras, grads[:, 3 if out.depth is None else 4 : channels])
        extra = self._stored_gradients()
        if absgrad:
            self._absolute_statistics(stats["absgrad"], grads[:, channels + 5 : channels + 7], fwd.radii, width, height)

        means = g.params.raw["means"].data
        sh0, m0, v0 = self._moments("sh0")
        shN, mN, vN = self._moments("shN")
        k = shN.shape[1]
        v_means = torch.zeros_like(means)  # the colours depend on the view direction
        lazy = (self._last, step, tables[0], tables[1], *hyper0[1:], tables[2], tables[3], *hyperN[1:], 0.0)
        head = (1, n, k, 3, _SH_BWD_ROWS, means, fwd.viewmat, v_colors, stride)
        args = (*head, sh0, m0, v0, shN, mN, vN, *lazy, v_means)
        smem = 2 * _SH_BWD_ROWS * k * 3 * 4 + (3 * _SH_BWD_ROWS + 1 + 32) * 4
        name = f"cs_sh_colors_lazy_bwd_adam_d{fwd.degree}_{_bits(mN)}"
        cuda.launch(name, device, cuda.blocks(n, _SH_BWD_ROWS), _SH_BWD_ROWS * 3, args, smem)

        head = (n, fwd.viewmat, fwd.K, width, height, fwd.radii, fwd.conics, v_means2d, v_depths, v_conics)
        adam = self._adam_block
        if "means" in extra:
            v_means.add_(extra["means"])
        blocks = (*adam("means", step, v_means), *adam("quats", step, extra.get("quats")))
        blocks += (
            *adam("scales", step, extra.get("scales")),
            *adam("opacities", step, extra.get("opacities"), fwd.logits),
        )
        grad2d, count = stats.get("grad", (None, None))
        tail = (v_opacities, stride, 1, grad2d, count, width / 2, height / 2)
        args = (*head, stride, stride, *blocks, *tail)
        cuda.launch("cs_projection_geometry_adam", device, cuda.blocks(n), 256, args)

        self.step = step
        for name in _ACTIVATIONS:
            self.optimizer.state[g.params.raw[name]]["step"].fill_(step)

"""A training run: `for view in run.views(): run.update(loss(run, view))`.

The run hands out views, renders them, takes the optimiser step and calls the rules that add and remove Gaussians. The
loss is the caller's. `Run` keeps the promises that a hand-written loop would have to know about: which tier can take a
step, what a strategy measures, what is learned next to the Gaussians, and that a seed or a checkpoint repeats a run.
"""

from __future__ import annotations

import copy
import logging
import sys
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, is_dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Unpack

import torch

from camelsplat.data.scene import to_unit
from camelsplat.data.view import View
from camelsplat.ops import cuda
from camelsplat.render import (
    render,
    resolve_backend,
    resolve_device,
)
from camelsplat.scene.gaussians import EmptyError, Gaussians, from_points, knn_mean_distance
from camelsplat.train.average import Average
from camelsplat.train.budget import BudgetStrategy
from camelsplat.train.dropout import Dropout
from camelsplat.train.fused import FusedStep, NeedsCuda
from camelsplat.train.loss import image_loss
from camelsplat.train.mcmc import MCMCStrategy
from camelsplat.train.mip import Mip3DFilter, bake
from camelsplat.train.refine import AppearanceCorrection, BilateralGrid, PoseRefinement
from camelsplat.train.schedule import ResolutionSchedule
from camelsplat.train.settings import EXTENT, Settings, TrainConfig, known
from camelsplat.train.strategy import COLLECTED, DefaultStrategy, Statistics

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch import Tensor

    from camelsplat.data.scene import Scene
    from camelsplat.ops.reference import RenderOutput

log = logging.getLogger(__name__)
PROGRESS = 1000  # steps between two lines of progress, and between two looks for values that are not finite
CHECKPOINT_FORMAT = 4  # goes up when `Run.save` changes what it writes
_FREE = {"device", "backend", "cache_images"}  # settings that may change where a checkpoint goes on
_PLAIN = (bool, int, float, str, type(None))
_Render = tuple["RenderOutput", View, list["Tensor"]]  # with what has a gradient if the loss used it
Rule = Callable[["Run"], None]
Loss = Callable[["Run", View], "Tensor | Mapping[str, Tensor]"]
STRATEGIES: dict[str, Callable[..., Rule]] = {
    "classic": DefaultStrategy,
    "budget": BudgetStrategy,
    "mcmc": MCMCStrategy,
}


class Run:
    """One training run, step by step.

        run = cs.Run(train, steps=7_000)
        for view in run.views():
            run.update(cs.image_loss(run.render(view).image, view.image))
        cs.save(run.gaussians, "scene.ply")

    `cs.fit` is this loop. On a GPU a step runs in the fused kernels as long as the loss asks for nothing they lack.

    Attributes:
        gaussians: The set that is trained.
        optimizer: Its Adam, one group per attribute. The run steps it, and writes the learning rate of the means;
            other rates may be changed at any time.
        strategy: The rules that add and remove Gaussians.
        learn: Optimisers of what else is learned.
        step: Number of completed steps.
        extent: Size of the scene, the unit of the means' learning rate and of size thresholds.
        rng: CPU generator for the random draws of a rule; seeded, and part of a checkpoint.
        state: Whatever a rule or a loss remembers from step to step (numbers, strings, tensors, lists, dicts); part of
            a checkpoint.
        losses: The terms of the last loss by name, detached and on the device.
        backend_reason: Why the run is not on the fused tier; None if it is.
        config: The resolved settings.
    """

    def __init__(
        self,
        scene: Scene | None = None,
        *,
        strategy: str | Rule | Sequence[str | Rule] | None = "budget",
        budget: int | None = None,
        gaussians: Gaussians | None = None,
        steps: int = 30_000,
        learn: torch.optim.Optimizer | Sequence[torch.optim.Optimizer] = (),
        extent: float | None = None,
        backend: str = "auto",
        seed: int = 0,
        **settings: Unpack[Settings],
    ) -> None:
        """Set up a run; nothing is trained yet.

        Args:
            scene: The training photos (`Scene.split` holds some out). Without one there is no `views()`: render views
                of your own.
            strategy: How the set grows. `"budget"` ends at `budget` Gaussians, placed where the images need them;
                `"classic"` is the rule of the 3DGS paper, which finds its own number; `"mcmc"` is 3DGS-MCMC, to
                `budget`. Or a function `rule(run)` of your own, or one from `camelsplat.strategies` with other
                settings; several in a list are called in order; None keeps the set as it is. A rule is called without
                gradients, before the first step and after every step but the last.
            budget: Gaussians to end with, for the strategies that are named and have one (1,000,000).
            gaussians: Start from a copy of these instead of the scene's point cloud. A set larger than `budget` stays
                larger: the strategies only add up to it.
            steps: Training steps.
            learn: Optimisers of anything else the loss depends on, stepped along.
            extent: Size of the scene, if there is none to measure or another one is wanted.
            backend: `"fused"` runs whole steps in kernels, `"cuda"` is autograd over kernels, `"reference"` is plain
                PyTorch. `"auto"` is the fused tier on a GPU and changes to cuda, once, at the first step that needs it.
            seed: Seed of everything random.
            **settings: See `Settings`.
        """
        if isinstance(scene, tuple):
            msg = "one scene, not a pair: train, test = scene.split(), and then the first"
            raise TypeError(msg)
        known(settings, Run.__init__, STRATEGIES)
        self.config = config = TrainConfig(steps=steps, seed=seed, backend=backend, **settings)
        device = resolve_device(config.device)
        self.strategy = _rules(strategy, budget)
        self.learn = [learn] if isinstance(learn, torch.optim.Optimizer) else list(learn)
        self._scene = scene
        self.gaussians = (self._first() if gaussians is None else _all_train(gaussians).copy()).to(device)
        for name in [name for name in self.gaussians.buffers if name.startswith(COLLECTED)]:
            del self.gaussians.buffers[name]
        if not config.mip:
            bake(self.gaussians)
        if extent is None and scene is None:
            msg = (
                "without a scene, give `extent`: its size, such as the distance from the outer cameras to their middle"
            )
            raise ValueError(msg)
        size = scene.extent() if extent is None and scene is not None else float(extent or 0.0)
        self.extent = size or EXTENT  # one photo, or all from one place: there is no distance to measure
        self._settings = _settings(config, self.strategy, self.extent, scene)  # before a rule has changed itself

        self._auto = backend == "auto"
        self.backend_reason = self._beyond_fused()
        if self.backend_reason and backend == "fused":
            raise NeedsCuda(self.backend_reason)
        tier = resolve_backend(backend, device, fused=self.backend_reason is None)
        if tier != "fused":
            self.backend_reason = f"{tier!r} was asked for" if not self._auto else self.backend_reason or f"on {device}"
        if self._auto and tier == "cuda":
            log.warning("cuda tier, which is slower: the fused one cannot train with %s", self.backend_reason)
        self.config = replace(config, device=str(device), backend=tier)

        self.step = 0
        self.rng = torch.Generator().manual_seed(seed)
        self.state: dict[str, Any] = {}
        self.losses: dict[str, Tensor] = {}
        self._collected: dict[tuple[int, str], Statistics] = {}
        self._rule = -1  # which rule is running
        self._renders: list[_Render] = []  # of the step so far, with gradient
        self._changed = False  # the set, after a render of this step
        self._stepping: list[bool] = []
        self.gaussians.on_change.append(_forwarded(weakref.ref(self)))
        self._new_optimizer()
        self._means_lr = next(g["lr"] for g in self.optimizer.param_groups if g["name"] == "means")
        self._order_rng = torch.Generator().manual_seed(seed)
        self._order: list[int] = []
        self._handed: list[int] = []  # views of the step so far
        self._load_scene()
        self._set_up_options()
        self._apply_rules()

    # ------------------------------------------------------------------------------------------ set-up

    def _first(self) -> Gaussians:
        """Gaussians from the scene's point cloud, with the start values that the strategy brings."""
        config, scene = self.config, self._scene
        if scene is None or scene.points is None or scene.point_colors is None or not len(scene.points):
            msg = "there is no point cloud to start from: pass `gaussians`"
            raise ValueError(msg)

        def value(name: str, usual: float) -> float:
            found = [getattr(source, name, None) for source in (config, *self.strategy)]
            return next((v for v in found if v is not None), usual)

        points, colors = scene.points, scene.point_colors
        limit = min((n for rule in self.strategy if (n := getattr(rule, "budget", None)) is not None), default=None)
        if limit is not None and len(points) > limit:  # a strategy with a budget grows the set, it does not shrink it
            keep = torch.randperm(len(points), generator=torch.Generator().manual_seed(config.seed))[:limit]
            keep = keep.sort().values
            points, colors = points[keep], colors[keep]
        points = points.to(resolve_device(config.device))  # the neighbour search is much faster on a GPU
        return from_points(
            points,
            colors,
            sh_degree=config.sh_degree,
            opacity=value("init_opacity", 0.1),
            device=points.device,
            scale=knn_mean_distance(points).clamp_min(1e-7) * value("init_scale", 1.0),
        )

    def _beyond_fused(self) -> str | None:
        """What of this run the fused tier cannot do, in words; None if it can do all of it."""
        reasons = {
            "the Mip-Splatting filters": self.config.mip,
            "learned cameras (pose_opt)": self.config.pose_opt,
            "one colour per Gaussian (SH degree 0)": self.gaussians.params["shN"].shape[1] == 0,
            "SH degree 4": self.config.sh_degree > 3 and self.gaussians.params["shN"].shape[1] > 15,  # noqa: PLR2004
        }
        return next((what for what, present in reasons.items() if present), None)

    def _load_scene(self) -> None:
        """The cameras on the device; the photos decoded now, not one at a time inside the loop."""
        means, scene = self.gaussians.params["means"], self._scene
        self._background = torch.as_tensor(self.config.background, dtype=means.dtype, device=means.device)
        self._photos: dict[int, Tensor] = {}
        if scene is None:
            return
        self._viewmats, self._Ks = scene.viewmats.to(means), scene.Ks.to(means)
        scene.preload()
        if not self.config.cache_images and means.is_cuda:
            scene.images = [image.pin_memory() for image in scene.images]

    def _set_up_options(self) -> None:
        """The built-in options that were asked for, each with a state of its own."""
        config = self.config
        kinds = {"affine": AppearanceCorrection, "bilateral": BilateralGrid}
        if isinstance(config.appearance, str) and config.appearance not in kinds:
            msg = f"unknown appearance {config.appearance!r}; available: {list(kinds)}"
            raise ValueError(msg)
        self._schedule = _own(
            config.resolution_schedule, lambda x: ResolutionSchedule(max_factor=x, until=config.resolution_until)
        )
        self._pose = _own(config.pose_opt, lambda _: PoseRefinement())
        self._appearance = _own(config.appearance, lambda kind: kinds[kind]())
        self._mip = _own(config.mip, lambda _: Mip3DFilter())
        self._dropout = _own(config.dropout, Dropout)
        self._average = _own(config.average, Average)
        for option in self._options:
            if self._scene is None and not isinstance(option, (Dropout, Average)):
                msg = f"{type(option).__name__} needs a scene"
                raise ValueError(msg)
            option.setup(self)

    @property
    def _options(self) -> list[ResolutionSchedule | PoseRefinement | AppearanceCorrection | BilateralGrid | Any]:
        every = (self._schedule, self._pose, self._appearance, self._mip, self._dropout, self._average)
        return [option for option in every if option is not None]

    # ------------------------------------------------------------------------------------------- views

    @property
    def steps(self) -> int:
        """Number of steps of the whole run."""
        return self.config.steps

    @property
    def backend(self) -> str:
        """The tier the run is on: `"fused"`, `"cuda"` or `"reference"`."""
        return self.config.backend

    @property
    def scene(self) -> Scene:
        """The training photos, with the cameras as they are refined so far."""
        if self._scene is None:
            msg = "this run was built without a scene: render views of your own and call run.update(loss)"
            raise ValueError(msg)
        if self._pose is None or not self._pose.rows:  # while the options are set up
            return self._scene
        return replace(self._scene, viewmats=self._pose.viewmats(self._scene.viewmats))

    def views(self) -> Iterator[View]:
        """The views to train on, in random order, until the run has taken all its steps.

        What changes the camera or the photo has been done: a view is as small as `resolution_schedule` wants it and
        has the refined camera of `pose_opt`. Steps are counted by `update`, so `continue` skips a view, and several
        views can share one update.
        """
        views, self._handed = len(self.scene), []
        while self.step < self.steps:
            if len(self._handed) == 2 * views:  # by then every view was there, wherever in the order the step began
                msg = f"every one of the {views} views without a run.update(loss): the run would never end"
                raise RuntimeError(msg)
            if not self._order:
                self._order = torch.randperm(views, generator=self._order_rng).tolist()
            self._handed.append(self._order.pop())
            yield self._view(self._handed[-1])

    def _view(self, i: int) -> View:
        """Training view `i` as this step sees it."""
        scene = self.scene if self._scene is None else self._scene
        view = View(
            self._viewmats[i],
            self._Ks[i],
            *scene.sizes[i],
            image=self._photo(i),
            name=scene.names[i],
        )
        if self._schedule is not None:
            view = self._schedule.shrunk(view, self.step)
        return view if self._pose is None else self._pose.refined(view, self.step)

    def _photo(self, i: int) -> Tensor:
        """Photo `i` `[H, W, 3]` in `[0, 1]` on the device (kept there if `cache_images`)."""
        scene = self.scene if self._scene is None else self._scene
        device, dtype = self._background.device, self._background.dtype
        if not self.config.cache_images:
            return to_unit(scene.raw(i).to(device, non_blocking=True), dtype)
        if i not in self._photos:
            self._photos[i] = scene.raw(i).to(device)
        return to_unit(self._photos[i], dtype)

    # ------------------------------------------------------------------------------------------ render

    def render(self, view: View, **as_render: Any) -> RenderOutput:  # noqa: ANN401 - see `camelsplat.render.render`
        """Render the Gaussians as this step sees them, on the tier of the run; takes what `camelsplat.render` takes.

        With gradients enabled the render is part of the step: strategies measure it, and `dropout` hides its share.
        Under `torch.no_grad()` it takes no part in the step. If it asks for something the fused tier does not draw,
        reading the colours rounds Adam's 16-bit moments once more, which changes the run a little; not with
        `deterministic=True`.
        """
        config, params = self.config, self.gaussians.params.raw
        learns = torch.is_grad_enabled() and self.step < self.steps
        given = {name: value for name, value in as_render.items() if value is not None and value is not False}
        if self._mip is not None and self.step < self.steps:
            self._mip.refresh(self)
        beyond = None if self._fused is None else _beyond(view, given)
        if learns and beyond:
            if self._renders:
                raise NeedsCuda(beyond)
            self._leave_fused(beyond)  # nothing of this step has to be repeated
        view = replace(view, viewmat=view.viewmat.to(params["means"]), K=view.K.to(params["means"]))
        options: dict[str, Any] = {
            "sh_degree": config.active_sh_degree(self.step),
            "background": self._background,
        }
        shown = params["opacities"]
        if learns and self._dropout is not None:
            if "opacities" in given:
                msg = "dropout hides Gaussians by their opacities: it cannot be used with `opacities` of your own"
                raise ValueError(msg)
            shown = self._dropout.shown(shown)
        with cuda.deterministic(config.deterministic):
            if self._fused is not None and beyond is None:
                out = self._render_fused(self._fused, view, shown, options | given)
                leaves = [out.image, out.alpha, *([] if out.depth is None else [out.depth]), *out.extras.values()]
                leaves += [out.means2d, out.depths]  # for these `_fused_step` changes the tier
                for leaf in leaves if learns else ():
                    leaf.requires_grad_()  # `FusedStep.backward` reads their gradients
            else:
                out = self._render_autograd(view, shown, options | given, learns=learns)
                leaves = [out.means2d]
        if learns:
            self._renders.append((out, view, leaves))
            self._changed = False
            if self._pose is not None and view.viewmat.requires_grad and view.name in self._pose.rows:
                self._pose.touched.add(view.name)
        return out

    def _render_fused(self, fused: FusedStep, view: View, logits: Tensor, options: dict[str, Any]) -> RenderOutput:
        background = torch.as_tensor(options["background"]).to(self._background)
        camera = (view.viewmat, view.K, view.width, view.height)
        rest = {name: value for name, value in options.items() if name != "background"}
        return fused.forward(*camera, background=background, logits=logits.data, **rest)

    def _render_autograd(self, view: View, logits: Tensor, options: dict[str, Any], *, learns: bool) -> RenderOutput:
        absgrad = learns and any(what == "absgrad" for _, what in self._collected)
        options = {"absgrad": absgrad, "antialiased": bool(self.config.mip)} | options
        params, stored = self.gaussians.params.raw, self.gaussians.params.raw["opacities"]
        params["opacities"] = logits  # ty: ignore[invalid-assignment] - of this step, see `Dropout.shown`
        try:
            out = render(self.gaussians, view, backend=self.backend, **options)
        finally:
            params["opacities"] = stored
        if learns and self._collected and len(out.radii) != len(self.gaussians):
            msg = (
                f"the strategy measures the {len(self.gaussians)} Gaussians of the set, but {len(out.radii)} of your "
                "own were rendered: use strategy=None or a rule that collects nothing"
            )
            raise ValueError(msg)
        return out

    def corrected(self, image: Tensor, view: View) -> Tensor:
        """The rendered `image` with the colours of the photo of `view`, as `appearance` learns them.

        The image as it is if `appearance` is off or has not begun, and for a view that is not a training photo.
        """
        return image if self._appearance is None else self._appearance.corrected(image, view.name, self.step)

    def _leave_fused(self, what: str) -> None:
        """Go on with autograd over kernels from here; the moments stay."""
        if self._fused is None:
            return
        if not self._auto:
            raise NeedsCuda(what)
        self._fused.detach()
        self._fused, self.backend_reason = None, what
        self._renders.clear()  # the step begins again
        self.config = replace(self.config, backend="cuda")
        self._fit_optimizer_to_tier()
        log.warning("cuda tier from step %d on, which is slower: the fused one cannot train with %s", self.step, what)

    # ------------------------------------------------------------------------------------------ update

    def update(self, loss: Tensor | Mapping[str, Tensor] | None = None) -> None:
        """Take one step down the gradient of `loss`, then let the rules act.

        Gradients that are left from other work are cleared first. A loss over several renders is to be their mean: the
        statistics of a strategy are scaled for that.

        Args:
            loss: A number, or named terms, which are added up and kept in `losses`. If omitted, what your own
                `loss.backward()` left in the Gaussians is used (not on the fused tier).

        Raises:
            NeedsCuda: The fused tier cannot take the step (`fit` goes on with the cuda tier and repeats the loss).
        """
        if self.step >= self.steps:
            msg = f"the run is over after its {self.steps} steps; `steps` sets their number"
            raise RuntimeError(msg)
        _all_train(self.gaussians)
        renders, self._renders = self._renders, []
        with cuda.deterministic(self.config.deterministic):
            terms = self._backward(loss, renders)
            counted = self._counted(renders)
            for group in self.optimizer.param_groups:
                if group["name"] == "means" and group["lr"]:  # 0 holds them still
                    group["lr"] = self._means_lr * self.config.means_lr_final ** (self.step / self.steps)
            if self._fused is None:
                self._autograd_step(counted)
            else:
                self._fused_step(self._fused, counted, whole=loss is not None)
        self.losses = {name: value.detach() for name, value in terms.items()}
        for optimizer in self.learn:
            optimizer.step()
        for option in filter(None, (self._pose, self._appearance)):
            option.take_step()
        self._clear_gradients()
        self._changed = False
        self._handed = []
        self.step += 1
        self._end_step(last=self.step == self.steps)

    def _end_step(self, *, last: bool) -> None:
        if self._average is not None:
            self._average.after_step(self)
        if self._dropout is not None:
            self._dropout.after_step(self.gaussians.params.raw["opacities"], last=last)
        if self.step % PROGRESS == 0 or last:  # reading a value waits for the GPU: not every step
            self._check_finite()
        if not last:  # after the last step nothing would train on the change
            self._apply_rules()

    def _backward(self, loss: Tensor | Mapping[str, Tensor] | None, renders: list[_Render]) -> dict[str, Tensor]:
        """Gradients of the loss and of the terms that options and rules add; returns all terms."""
        terms: dict[str, Tensor] = {}
        if loss is not None:
            self._clear_gradients()
            for leaf in (leaf for _, _, leaves in renders for leaf in leaves):
                leaf.grad = None
            terms = dict(loss) if isinstance(loss, Mapping) else {"loss": loss}
            self._check_loss(terms)
        else:
            self._counted(renders)  # now: the terms of a strategy add gradients of their own
        for source in (self._pose, self._appearance, *self.strategy):
            penalty = getattr(source, "penalty", None)
            for name, value in ({} if penalty is None else penalty(self)).items():
                terms[name] = terms[name] + value if name in terms else value  # the loss may have used the name
        if terms:
            # The graph behind the extras is used once more by the fused step, which gets their gradients from here.
            again = self._fused is not None and any(self._fused.extras_with_graph(out) for out, _, _ in renders)
            torch.stack(list(terms.values())).sum().backward(retain_graph=again)
        return terms

    def _check_loss(self, terms: dict[str, Any]) -> None:
        """Refuse a loss that is not a number, or that nothing can be learned from."""
        for name, value in terms.items():
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                got = f"of shape {list(value.shape)}" if isinstance(value, torch.Tensor) else type(value).__name__
                msg = f"a loss is a tensor with one number, such as `.mean()` returns: {name!r} is {got}"
                raise ValueError(msg)
        if not any(value.requires_grad for value in terms.values()):
            self._check_finite()  # Gaussians that are not numbers are not drawn, and leave no gradient
            msg = (
                "the loss has no gradient: it was detached or made under torch.no_grad(), it does not depend on "
                "run.render, or the camera sees no Gaussian"
            )
            raise ValueError(msg)

    def _check_finite(self) -> None:
        """Refuse Gaussians that are not numbers; they would stay so, and end up in the file."""
        for name, values in self.gaussians.params.raw.items():
            rows = int((~values.detach().isfinite()).reshape(len(values), -1).any(dim=1).sum())
            if rows:
                msg = (
                    f"{name} of {rows} Gaussians are not finite after {self.step} steps: a term of the loss has no "
                    "finite gradient, like the root of 0 or a division by 0. "
                    "torch.autograd.set_detect_anomaly(True) finds it"
                )
                raise FloatingPointError(msg)

    def _counted(self, renders: list[_Render]) -> list[_Render]:
        """The renders that the loss used. Refuses a step that would leave out something that was asked for."""
        counted = [r for r in renders if any(leaf.grad is not None for leaf in r[2])]
        learned = [*self.gaussians.params.raw.values(), *(p for o in self.learn for p in _parameters(o))]
        if self.step == 0:
            _in_range([view for _, view, _ in counted])
        msg = None
        if self._appearance is not None and not self._appearance.called:
            msg = (
                "appearance is on, but the loss does not use it: compare run.corrected(out.image, view) with the photo"
            )
        elif self._changed and not counted:
            msg = "the set of Gaussians changed between run.render and run.update: change it in a rule, or afterwards"
        elif not counted and all(p.grad is None for p in learned):
            msg = (
                "no gradient has reached a Gaussian or anything in `learn`: call run.update(loss), or loss.backward() "
                "before run.update()"
            )
        elif self._collected and not counted:
            msg = (
                "the strategy measures how the loss pulls at what run.render drew, and no gradient reached a "
                "run.render in this step: use it instead of camelsplat.render, or strategy=None"
            )
        if msg is not None:
            raise RuntimeError(msg)
        return counted

    def _clear_gradients(self) -> None:
        self.optimizer.zero_grad()
        for optimizer in self.learn:
            optimizer.zero_grad()
        for option in filter(None, (self._pose, self._appearance, self._dropout)):
            option.clear_gradient()

    def _fused_step(self, fused: FusedStep, counted: list[_Render], *, whole: bool) -> None:
        beyond = None if whole else "update() without the loss"
        if len(counted) != 1:
            beyond = "several renders in one step" if counted else "a loss that does not use run.render"
        elif used := [name for name in ("means2d", "depths") if getattr(counted[0][0], name).grad is not None]:
            beyond = f"a loss on `{used[0]}` of a render"
        if beyond:
            raise NeedsCuda(beyond)
        stats: dict[str, list[Statistics]] = {}
        for (_, what), collected in self._collected.items():
            stats.setdefault(what, []).append(collected)
        # The kernels add to one pair of sums; two rules that measure the same get the step's through a third.
        sums = {
            what: (s[0].total, s[0].seen)
            if len(s) == 1
            else (torch.zeros_like(s[0].total), torch.zeros_like(s[0].seen))
            for what, s in stats.items()
        }
        fused.backward(counted[0][0], stats=sums)
        for what, several in stats.items():
            for collected in several if len(several) > 1 else ():
                collected.total.add_(sums[what][0])
                collected.seen.add_(sums[what][1])
        if self._dropout is not None:
            self._dropout.write_back(self.gaussians.params.raw["opacities"])

    def _autograd_step(self, counted: list[_Render]) -> None:
        raw = self.gaussians.params.raw
        if self._dropout is not None:
            self._dropout.merge_gradient(raw["opacities"])
        for param in raw.values():
            if param.grad is None:  # e.g. `shN` while the SH degree is 0
                # Adam counts every step for every attribute; without this the bias correction would depend on
                # when an attribute first got a gradient.
                param.grad = torch.zeros_like(param)
        for out, view, _ in counted if self._collected else ():
            half = out.means2d.new_tensor([view.width / 2, view.height / 2])
            visible = out.radii > 0
            for (_, what), collected in self._collected.items():
                grad = out.means2d_abs if what == "absgrad" else out.means2d.grad
                if grad is None:
                    continue
                pull = torch.where(visible, (grad * half).norm(dim=-1), 0.0)
                collected.total.add_(pull if len(counted) == 1 else pull * len(counted))
                collected.seen.add_(visible)
        self._stepping.append(True)
        try:
            self.optimizer.step()
        finally:
            self._stepping.pop()

    def train(
        self,
        loss: Loss | None = None,
        *,
        progress: bool | Callable[[Run], None] = False,
        until: int | None = None,
    ) -> None:
        """The whole loop, or that up to step `until`, as `camelsplat.fit` runs it."""
        loss = loss or photometric
        until = self.steps if until is None else until
        if self.step >= until:
            return
        for view in self.views():
            beyond = None
            try:
                self._take(loss, view)
            except NeedsCuda as need:
                if not self._auto:
                    raise
                beyond = need.what
            if beyond is not None:  # not in the handler, which would keep the tensors of the first try
                self._leave_fused(beyond)
                self._take(loss, view)
            if callable(progress):
                progress(self)
            elif progress and (self.step % PROGRESS == 0 or self.step == self.steps):
                value = float(torch.stack(list(self.losses.values())).sum())
                sys.stderr.write(f"step {self.step:6d}  loss {value:.4f}  gaussians {len(self.gaussians)}\n")
            if self.step == until:
                break

    def _take(self, loss: Loss, view: View) -> None:
        value = loss(self, view)
        if value is None:
            msg = f"the loss {getattr(loss, '__name__', loss)} returned nothing: it has to end with `return`"
            raise ValueError(msg)
        self.update(value)

    # ------------------------------------------------------------------------------------------- rules

    @torch.no_grad()
    def _apply_rules(self) -> None:
        before = len(self.gaussians)
        for index, rule in enumerate(self.strategy):
            self._rule, name = index, getattr(rule, "__name__", type(rule).__name__)
            try:
                returned = rule(self)
            except EmptyError as e:
                msg = f"the rule {name} would remove every Gaussian, after {self.step} steps"
                raise EmptyError(msg) from e
            if callable(returned):
                msg = f"the rule {name} returned another one instead of acting: write {name}(...)"
                raise TypeError(msg)
        self._rule = -1
        if len(self.gaussians) != before:
            # The arrays are new ones of another size. PyTorch would keep the memory of the old ones, several times what
            # is in use (room: 10.3 GB held for 2.4 GB). Giving it back costs no measurable time.
            torch.cuda.empty_cache()

    def collect(self, what: Literal["grad", "absgrad"] = "grad") -> Statistics:
        """Measure from now on how the loss pulls at each Gaussian on the screen; returns the sums so far.

        `"grad"` is the norm of the gradient of the projected centre (3DGS), `"absgrad"` adds up its absolute value per
        pixel (AbsGS). Every rule has sums of its own.
        """
        if what not in {"grad", "absgrad"}:
            msg = f'collect what? "grad" or "absgrad", not {what!r}'
            raise ValueError(msg)
        key = (self._rule, what)
        if key not in self._collected:
            self._collected[key] = Statistics(self._collected, key, self.gaussians)
        return self._collected[key]

    def _set_changes(self, *, moves: bool) -> None:
        """Values of the set are about to be written, or its rows to move."""
        if self._average is not None:
            self._average.forget()
        if not moves:
            return
        self._changed |= bool(self._renders)  # once is enough: a second change finds no renders
        self._renders.clear()
        for option in (self._mip, self._dropout):
            if option is not None:
                option.forget()

    # --------------------------------------------------------------------------------------- optimiser

    def _new_optimizer(self) -> None:
        g, allowed = self.gaussians, self._stepping
        g.optimizers.clear()
        self.optimizer = g.optimizer(lr_scale={"means": self.extent})
        exact = self.config.deterministic
        self._fused = FusedStep(g, self.optimizer, exact=exact) if self.backend == "fused" else None
        self._fit_optimizer_to_tier()

        def guard(*_: object) -> None:
            if not allowed:
                msg = "run.optimizer is stepped by the run: call run.update(loss) instead"
                raise RuntimeError(msg)

        self.optimizer.register_step_pre_hook(guard)

    def _fit_optimizer_to_tier(self) -> None:
        """PyTorch's fused update where autograd drives the step on a GPU; `FusedStep` brings its own."""
        device = self.gaussians.device
        fused = True if self.backend == "cuda" and device.type == "cuda" else None
        for group in (self.optimizer.defaults, *self.optimizer.param_groups):
            group["fused"] = fused
        for state in self.optimizer.state.values():
            state["step"] = state["step"].to(device if fused else "cpu")

    # -------------------------------------------------------------------------------------- checkpoint

    def save(self, path: Path | str) -> None:
        """Write a checkpoint from which `load` continues bit-identically on the same device.

        It holds the Gaussians, what the optimisers in `learn` train, and `state`. Written in the middle of a step, it
        goes back to the first view of that step. A file that is there is replaced only when the new one is whole.
        """
        if Path(path).suffix in {".ply", ".spz", ".sog"}:
            msg = f"run.save writes a checkpoint; the scene for a viewer: camelsplat.save(run.gaussians, {str(path)!r})"
            raise ValueError(msg)
        state = {
            "format": CHECKPOINT_FORMAT,
            "step": self.step,
            "params": {k: v.detach() for k, v in self.gaussians.params.items()},
            "buffers": self.gaussians.buffers,
            "optimizer": self.optimizer.state_dict(),
            "learn": [[o.state_dict(), [p.detach() for p in _parameters(o)]] for o in self.learn],
            "order": self._order + self._handed[::-1],
            "rng": [self.rng.get_state(), self._order_rng.get_state()],
            "state": self.state,
            "options": {type(o).__name__: o.state_dict() for o in self._options},
            "rules": len(self.strategy),
            "collected": list(self._collected),
            "backend": [self.backend, self.backend_reason],
            "settings": self._settings,
        }
        partial = Path(f"{path}.partial")
        torch.save(state, partial)
        partial.replace(path)

    def load(self, path: Path | str) -> None:
        """Continue from a checkpoint of `save`, in a run that was built with the same arguments.

        Raises:
            ValueError: The file was written by a version of camelSplat with another checkpoint format, or by a run
                with other settings, attributes or rules. `device`, `backend` and `cache_images` may differ.
        """
        state = torch.load(path, map_location=self.gaussians.device, weights_only=True)
        self._check_origin(path, state)
        g = self.gaussians
        if self._fused is not None:
            self._fused.detach()
        g.params.raw.update({name: torch.nn.Parameter(state["params"][name]) for name in g.params})
        g.buffers = dict(state["buffers"])
        self._new_optimizer()
        dtype = g.params["means"].dtype
        for of in state["optimizer"]["state"].values():  # the fused tier writes 16 bits, torch.optim wants these
            of.update(exp_avg=of["exp_avg"].to(dtype), exp_avg_sq=of["exp_avg_sq"].to(dtype))
        self.optimizer.load_state_dict(state["optimizer"])
        self._fit_optimizer_to_tier()
        if self._fused is not None:
            self._fused.step = self._fused.synced = state["step"]
        for optimizer, (inner, values) in zip(self.learn, state["learn"], strict=True):
            optimizer.load_state_dict(inner)
            for param, value in zip(_parameters(optimizer), values, strict=True):
                param.data.copy_(value)
        self.step, self._order, self.state = state["step"], list(state["order"]), state["state"]
        self._handed = []
        for generator, value in zip((self.rng, self._order_rng), state["rng"], strict=True):
            generator.set_state(value.cpu())
        for option, value in zip(self._options, state["options"].values(), strict=True):
            option.load_state_dict(value)
        self._collected.clear()
        for key in map(tuple, state["collected"]):
            self._collected[key] = Statistics(self._collected, key, g)
        backend, reason = state["backend"]
        if backend == "cuda" and self._auto:
            self._leave_fused(reason)

    def _check_origin(self, path: Path | str, state: dict[str, Any]) -> None:
        if state.get("format") != CHECKPOINT_FORMAT:
            msg = (
                f"{path} has checkpoint format {state.get('format')}, this version reads {CHECKPOINT_FORMAT}: "
                "continue the run with the version that wrote it"
            )
            raise ValueError(msg)
        kinds = [type(option).__name__ for option in self._options]
        here = {
            "attributes": (sorted(state["params"]), sorted(self.gaussians.params)),
            "options": (list(state["options"]), kinds),
            "rules": (state["rules"], len(self.strategy)),
            "optimisers in `learn`": (len(state["learn"]), len(self.learn)),
        }
        for what, (saved, now) in here.items():
            if saved != now:
                msg = f"{path} is of another run: its {what}: {saved}, here: {now}"
                raise ValueError(msg)
        before = state["settings"]
        if other := [f"{k} {before.get(k)}, now {v}" for k, v in self._settings.items() if before.get(k) != v]:
            msg = f"{path} is of a run with other settings ({'; '.join(other)})"
            raise ValueError(msg)

    def _release(self) -> Gaussians:
        """The trained set, free of what the run kept with it. Ends the run."""
        if self._fused is not None:
            self._fused.detach()
        for collected in list(self._collected.values()):
            collected.stop()
        self.gaussians.on_change.clear()
        self.gaussians.optimizers.clear()
        return self.gaussians


def photometric(run: Run, view: View) -> Tensor:
    """The loss of 3DGS."""
    return image_loss(run.corrected(run.render(view).image, view), view.image, ssim=run.config.ssim_weight)


def _all_train(gaussians: Gaussians) -> Gaussians:
    """Refuse frozen attributes: the kernels do not look at the flag, and a new set of rows would not have it."""
    if frozen := [name for name, values in gaussians.params.raw.items() if not values.requires_grad]:
        msg = f"{', '.join(frozen)}: requires_grad=False does not hold values still. Set the rate of their group to 0:"
        raise ValueError(msg + " run.optimizer.param_groups has them by name")
    return gaussians


def _in_range(views: list[View]) -> None:
    """Refuse photos that are far from `[0, 1]`; resampling may go a little beyond."""
    for view in views:
        low, high = (0.0, 0.0) if view.image is None else map(float, view.image.aminmax())
        if low < -0.5 or high > 1.5:  # noqa: PLR2004
            msg = f"the photo {view.name!r} goes from {low:g} to {high:g}: it has to be in [0, 1]"
            raise ValueError(msg)


def _rules(strategy: str | Rule | Sequence[str | Rule] | None, budget: int | None) -> list[Rule]:
    """The rules that `strategy` and `budget` stand for."""
    given: Any = strategy if isinstance(strategy, (list, tuple)) else [] if strategy is None else [strategy]
    for name in given:
        if getattr(name, "__module__", "") == "camelsplat.strategies":
            msg = f"strategies.{name.__name__} makes a rule: write strategies.{name.__name__}(...) or {name.__name__!r}"
            raise TypeError(msg)
        if not callable(name) and name not in STRATEGIES:
            msg = f"unknown strategy {name!r}; available: {sorted(STRATEGIES)}, or a function rule(run)"
            raise ValueError(msg)
    if budget is not None and not {"budget", "mcmc"} & {name for name in given if isinstance(name, str)}:
        msg = f'`budget` is for strategy="budget" and "mcmc", by name: {strategy!r} does not read it'
        raise ValueError(msg)
    size = {"budget": 1_000_000 if budget is None else int(budget)}  # 1e6 is one too
    rules = [STRATEGIES[r](**({} if r == "classic" else size)) if isinstance(r, str) else r for r in given]
    for n in (getattr(rule, "budget", None) for rule in rules):
        if n is not None and n < 1:
            msg = f"a budget is a number of Gaussians, 1 or more, not {n}"
            raise ValueError(msg)
    return rules


def _settings(config: TrainConfig, rules: list[Rule], extent: float, scene: Scene | None) -> dict[str, str]:
    """What the steps of a run depend on, in words."""
    kept = {f.name: getattr(config, f.name) for f in fields(config) if f.name not in _FREE}
    return {name: _words(value) for name, value in kept.items()} | {
        "strategy": ", ".join(map(_words, rules)),
        "extent": f"{extent:.4g}",
        "photos": "none" if scene is None else "{}, the first of {} x {}".format(len(scene), *scene.sizes[0]),
    }


def _words(value: Any) -> str:  # noqa: ANN401
    """A setting in words that are the same in every process (no addresses) and for equal numbers (1 for 1.0).

    Of an object that is no dataclass they name the public attributes that are plain values.
    """
    if hasattr(value, "tolist"):  # a tensor or an array, such as a background
        value = value.tolist()
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, _PLAIN):
        return repr(value)
    if isinstance(value, (tuple, list, set, frozenset)):
        inside = [_words(v) for v in value]
        return f"({', '.join(sorted(inside) if isinstance(value, (set, frozenset)) else inside)})"
    if hasattr(value, "__qualname__"):  # a function or a class
        return value.__qualname__
    if isinstance(value, Mapping):
        parts = {str(k): v for k, v in value.items()}
    elif isinstance(value, partial):
        parts = {"": value.func, **{str(i): v for i, v in enumerate(value.args)}, **value.keywords}
    elif is_dataclass(value):
        parts = {f.name: getattr(value, f.name) for f in fields(value) if f.repr}
    else:
        parts = {k: v for k, v in getattr(value, "__dict__", {}).items() if k[0] != "_" and _plain(v)}
    return f"{type(value).__name__}({', '.join(f'{k}={_words(v)}' for k, v in parts.items())})"


def _plain(value: object) -> bool:
    """A number, a string or None, or a tuple or list of such."""
    return all(map(_plain, value)) if isinstance(value, (tuple, list)) else isinstance(value, _PLAIN)


def _own(given: Any, make: Callable[[Any], Any]) -> Any:  # noqa: ANN401
    """The option that a setting asks for, new for this run: None, `make(given)`, or a copy of an object."""
    if not given:
        return None
    return make(given) if isinstance(given, (bool, int, float, str)) else copy.copy(given)


def _beyond(view: View, given: dict[str, Any]) -> str | None:
    """What of a render the fused tier cannot do."""
    asked = [name for name in given if name not in {"sh_degree", "background", "depth", "extras"}]
    if asked:
        return f"run.render(..., {asked[0]}=...)"
    channels = 3 + bool(given.get("depth")) + sum(value.shape[-1] for value in given.get("extras", {}).values())
    if channels > cuda.RASTER_WIDTHS[-1]:
        return f"more than {cuda.RASTER_WIDTHS[-1]} channels in one render ({channels})"
    if any(isinstance(x, torch.Tensor) and x.requires_grad for x in (view.viewmat, view.K, given.get("background"))):
        return "a learned camera or background"
    return None


def _forwarded(run: weakref.ref[Run]) -> Callable[[str | None], None]:
    """A callback for the set that does not keep the run, and with it all photos, alive."""

    def changed(name: str | None) -> None:
        owner = run()
        if owner is not None:
            owner._set_changes(moves=name is None)  # noqa: SLF001

    return changed


def _parameters(optimizer: torch.optim.Optimizer) -> list[Tensor]:
    return [p for group in optimizer.param_groups for p in group["params"]]

"""The command line: `camelsplat train`, `view`, `convert`, `poses`, `check` and more."""

from __future__ import annotations

import argparse
import ast
import copy
import functools
import importlib
import importlib.util
import inspect
import json
import logging
import os
import re
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from camelsplat import (
    __version__,
    _kernels,
)
from camelsplat.check import LIBRARY, check, format_findings
from camelsplat.data.load import load_scene, photo_folder
from camelsplat.data.sfm import reconstruct
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.eval.metrics import Lpips
from camelsplat.eval.protocols import (
    MIPNERF360_INDOOR,
    MIPNERF360_OUTDOOR,
    PROTOCOLS,
    evaluate,
    get_protocol,
    mipnerf360_image_folder,
)
from camelsplat.eval.repeat import format_summary, load_results, summarize
from camelsplat.eval.table import fill_flags, format_table, scene_table
from camelsplat.io import load, save
from camelsplat.io.sog import save_sog
from camelsplat.io.spz import save_spz
from camelsplat.render import BACKENDS, render, resolve_device
from camelsplat.scene.gaussians import Gaussians
from camelsplat.train.budget import BudgetStrategy
from camelsplat.train.mcmc import MCMCStrategy
from camelsplat.train.run import Run
from camelsplat.train.settings import TrainConfig
from camelsplat.train.strategy import DefaultStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from camelsplat.data.scene import Scene
    from camelsplat.data.view import View
    from camelsplat.eval.protocols import Protocol
    from camelsplat.train.run import Rule


def _commit() -> str | None:
    """Commit of the camelSplat checkout this runs from, if it is one: not that of a project it is installed in."""
    source = Path(__file__).parents[1]
    if source.name != "src" or not (source.parent / ".git").exists():  # a file in a worktree
        return None
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "-C", str(source), "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return out.stdout.strip() or None


def _device(args: argparse.Namespace) -> str:
    """CUDA. Without it only the built-in scene trains on the CPU unasked: a real one would seem to hang."""
    if torch.cuda.is_available():
        return "cuda"
    if args.synthetic:
        print(f"on the CPU: {_kernels.no_cuda_reason()}", flush=True)
        return "cpu"
    msg = f"{_kernels.no_cuda_reason()}. (--device cpu trains without a GPU, for tests and very small scenes)"
    raise SystemExit(msg)


def _kernel_needs(args: argparse.Namespace) -> None:
    """Stop before the scene is read (or its cameras are found) if the run needs kernels that cannot be loaded."""
    if torch.device(args.device).type != "cuda" or args.backend == "reference":
        return
    try:
        _kernels.load_module(LIBRARY, args.device)
    except _kernels.KernelUnavailableError as e:
        msg = f"{e}\n`camelsplat check` shows what is missing; --backend reference trains without kernels, slowly"
        raise SystemExit(msg) from e


def _config(args: argparse.Namespace) -> dict[str, Any]:
    """The settings that have an option."""
    return {
        "device": args.device,
        "seed": args.seed,
        "backend": args.backend,
        "deterministic": args.deterministic,
        "mip": args.mip,
        "pose_opt": args.pose_opt,
        "appearance": args.appearance,
        "dropout": args.dropout or 0.0,
        "resolution_schedule": args.resolution_schedule,
        "resolution_until": args.resolution_until,
        "cache_images": args.images_on == "device",
        "sh_degree": args.sh_degree,
    }


def _user_function(spec: str) -> Callable[..., Any]:
    """`--recipe`: the function `name` of `package:name` or `file.py:name`, with the keywords of `name(key=value)`."""
    match = re.fullmatch(r"(.+\.py|[\w.]+):(\w+)(\(.*\))?", spec)
    if match is None:
        msg = f"--recipe {spec!r}: expected package:name or file.py:name, optionally with name(key=value, ...)"
        raise SystemExit(msg)
    source, name, call = match.groups()
    keywords = {}
    if call:
        node = ast.parse(f"recipe{call}", mode="eval").body
        if not isinstance(node, ast.Call) or node.args or any(k.arg is None for k in node.keywords):
            msg = f"--recipe {spec!r}: keyword arguments only"
            raise SystemExit(msg)
        keywords = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg is not None}
    if source.endswith(".py"):
        folder = str(Path(source).resolve().parent)
        sys.path[:0] = [folder] if folder not in sys.path else []  # for what it imports, as with `python file.py`
        found = importlib.util.spec_from_file_location(Path(source).stem, source)
        if found is None or found.loader is None or not Path(source).is_file():
            msg = f"--recipe {spec!r}: no file {source}"
            raise SystemExit(msg)
        module = importlib.util.module_from_spec(found)
        sys.modules[found.name] = module  # dataclasses and pickling look the module up by name
        found.loader.exec_module(module)
    else:
        module = importlib.import_module(source)
    function = getattr(module, name, None)
    if not inspect.isfunction(function):
        msg = f"--recipe {spec!r}: {name} is not a function in {source}"
        raise SystemExit(msg)
    return functools.partial(function, **keywords)


# What the command does around a recipe. Of the other options a recipe gets those that were typed.
_AROUND = {"scene", "synthetic", "images", "downscale", "views", "all_photos", "out", "recipe", "run", "typed"}
_AROUND |= {"protocol", "lpips", "repeat", "skip_done"}


def _recipe_settings(args: argparse.Namespace) -> dict[str, Any]:
    """What a recipe is called with: the options that were typed, as arguments of `camelsplat.fit`."""
    known = _config(args) | {"steps": args.steps, "strategy": args.strategy, "budget": args.budget}
    typed = {{"images_on": "cache_images"}.get(name, name) for name in args.typed}
    unread = [f"--{name.replace('_', '-')}" for name in sorted(typed - known.keys() - _AROUND)]
    if unread:
        msg = (
            f"--recipe: {', '.join(unread)} would do nothing, as the recipe trains by itself. It can have arguments of "
            "its own, --recipe 'file.py:name(weight=0.1)', and write checkpoints with run.save and run.load"
        )
        raise SystemExit(msg)
    return {name: value for name, value in known.items() if name in typed}


def _strategy_needs(args: argparse.Namespace) -> None:
    """Stop if an option is given that the strategy does not read."""
    unread = {
        "classic": {"--budget": args.budget},
        "budget": {
            "--grad-threshold": args.grad_threshold,
            "--reset-opacity": None if args.reset_every else args.reset_opacity,
        },
        "mcmc": {
            "--grad-threshold": args.grad_threshold,
            "--absgrad": args.absgrad or None,
            "--reset-every": args.reset_every,
            "--reset-opacity": args.reset_opacity,
        },
    }
    given = [option for option, value in unread.get(args.strategy, {}).items() if value is not None]
    if given:
        msg = f"{', '.join(given)} has no effect with --strategy {args.strategy}"
        raise SystemExit(msg)
    if args.resolution_until is not None and not args.resolution_schedule:
        msg = "--resolution-until has no effect without --resolution-schedule"
        raise SystemExit(msg)


def _strategy(args: argparse.Namespace) -> Rule:
    """The densification strategy with the settings that were given."""
    if args.strategy == "mcmc":
        stop = {} if args.densify_stop is None else {"stop": args.densify_stop}
        return MCMCStrategy(budget=args.budget, **stop)
    schedule = {"stop": args.densify_stop, "reset_every": args.reset_every, "reset_opacity": args.reset_opacity}
    given = {k: v for k, v in schedule.items() if v is not None}
    if args.strategy == "budget":
        return BudgetStrategy(budget=args.budget, quiet=args.quiet_budget, **given)
    threshold = args.grad_threshold or (8e-4 if args.absgrad else 2e-4)  # absolute gradients are larger (gsplat)
    return DefaultStrategy(absgrad=args.absgrad, grad_threshold=threshold, **given)


def _name(args: argparse.Namespace) -> str:
    return "synthetic" if args.synthetic else Path(args.scene).absolute().name


def _scene(args: argparse.Namespace) -> tuple[Scene, str]:
    """The scene and its name."""
    if args.synthetic:
        return synthetic_scene()[0], "synthetic"
    root = Path(args.scene)
    return load_scene(root, images=args.images), _name(args)


def _memory(*, cuda: bool) -> dict[str, float | None]:
    """Peak GPU memory since the last call, which starts the count again."""
    if not cuda:
        return {"peak_memory_gb": None, "peak_reserved_gb": None}
    used, held = torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30
    torch.cuda.reset_peak_memory_stats()
    # held: the tensors in use plus what the allocator kept for later
    return {"peak_memory_gb": used, "peak_reserved_gb": held}


def _clock() -> float:
    """Seconds, when the GPU has done what it was given."""
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return time.perf_counter()


def _environment(config: TrainConfig, *, cuda: bool) -> dict[str, object]:
    return {
        "device": torch.cuda.get_device_name() if cuda else str(config.device),
        "backend": config.backend,
        "deterministic": config.deterministic,
        "seed": config.seed,
        "command": " ".join(sys.argv),
        "version": __version__,
        "commit": _commit(),
        "torch": torch.__version__,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _bench(args: argparse.Namespace) -> None:
    """Steps per second of training and frames per second of rendering, after a warm-up."""
    _kernel_needs(args)
    scene, name = _scene(args)
    scene = scene.downscaled(args.downscale)
    kind: Any = Run
    run = kind(scene, strategy=_strategy(args), steps=args.warmup + args.steps, **_config(args))
    cuda = run.gaussians.device.type == "cuda"
    run.train(until=args.warmup)
    _memory(cuda=cuda)
    start = _clock()
    run.train()
    train_seconds = _clock() - start

    views = [i % len(scene) for i in range(args.frames)]
    start = _clock()
    with torch.no_grad():
        for i in views:
            render(run.gaussians, scene.view(i), backend=run.backend, antialiased=args.mip)
    render_seconds = _clock() - start
    width, height = scene.sizes[0]
    result = {
        "scene": name,
        "resolution": [width, height],
        "gaussians": len(run.gaussians),
        "train_steps_per_second": args.steps / train_seconds,
        "render_frames_per_second": len(views) / render_seconds,
        "warmup_steps": args.warmup,
        "steps": args.steps,
        "frames": len(views),
        **_memory(cuda=cuda),
        **_environment(run.config, cuda=cuda),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


def _views(args: argparse.Namespace, scene: Scene, protocol: Protocol) -> tuple[list[int], list[int]]:
    if args.views:
        return args.views, []
    if args.all_photos or protocol.split is None:
        return list(range(len(scene))), []
    return protocol.split(scene)


class _Checkpoint:
    """`--checkpoint-every` / `--resume`: the state of the run in OUT/checkpoint.pt, with the training time so far.

    It is removed when the run has written its result.
    """

    def __init__(self, args: argparse.Namespace, out: Path, run: Run) -> None:
        self.every, self.path, self.run = args.checkpoint_every, out / "checkpoint.pt", run
        self.scene = _name(args)
        self.before = 0.0  # training seconds of the runs this one continues
        self.seconds = 0.0  # spent on files, not part of the training time
        self.resumed_at: int | None = None
        if args.resume and self.path.exists():
            try:
                run.load(self.path)
            except ValueError as e:
                msg = f"--resume: {e}"
                raise SystemExit(msg) from e
            self.before = run.state.pop("train_seconds")
            self.resumed_at = run.step
            print(f"resumed {self.path} at step {run.step}", flush=True)
        elif args.resume:
            print(f"no checkpoint in {out}: this run starts from the beginning", flush=True)

    def __call__(self, train_seconds: float) -> None:
        """Called after each step with the training time of this run up to it."""
        if not self.every or self.run.step % self.every:
            return
        began = time.perf_counter()
        self.run.state |= {"train_seconds": self.before + train_seconds, "scene": self.scene}
        self.run.save(self.path)
        self.seconds += time.perf_counter() - began

    def done(self) -> None:
        self.path.unlink(missing_ok=True)


def _train_needs(args: argparse.Namespace, protocol: Protocol) -> None:
    """Stop a run before it trains if what comes during or after the training would fail."""
    if Path(args.out).is_file():
        msg = f"--out {args.out} is a file; the results go into a folder"
        raise SystemExit(msg)
    name = _name(args)
    if protocol.name == "mipnerf360" and name in MIPNERF360_OUTDOOR + MIPNERF360_INDOOR:
        folder = mipnerf360_image_folder(name)
        other = [f"at --images {folder}"] * (args.images != folder) + ["without --downscale"] * (args.downscale != 1)
        if other:
            print(f"warning: published scores of {name} are {' and '.join(other)}; these will not compare", flush=True)
    if args.lpips and protocol.lpips_net is not None:
        try:
            Lpips(protocol.lpips_net)  # fetches the weights the first time
        except (ImportError, OSError) as e:
            msg = f"--lpips: {e}"
            raise SystemExit(msg) from e
    _kernel_needs(args)


@dataclass
class _Trained:
    """A run that is over, by the command's own loop or by a recipe.

    Attributes:
        gaussians: The trained set.
        scene: The training photos, with their cameras as they were refined.
        config: The settings, as far as the command knows them.
        about: What `result.json` says about the training.
        draw: How to render a view, if a recipe says so.
        checkpoint: To be removed when the result is written.
    """

    gaussians: Gaussians
    scene: Scene
    config: TrainConfig
    about: dict[str, object]
    draw: Callable[[View], Tensor] | None = None
    checkpoint: _Checkpoint | None = None


def _follow(args: argparse.Namespace, scene: Scene) -> _Trained:
    """Train by the function of `--recipe`."""
    recipe, settings, start = _user_function(args.recipe), _recipe_settings(args), _clock()
    returned = recipe(scene, **settings)
    gaussians, draw = returned if isinstance(returned, tuple) else (returned, None)
    if not isinstance(gaussians, Gaussians) or not (draw is None or callable(draw)):
        msg = f"--recipe {args.recipe}: a recipe returns the trained Gaussians, or (gaussians, draw) with draw(view)"
        raise SystemExit(msg)
    about: dict[str, object] = {"recipe": args.recipe, "settings": settings, "train_seconds": _clock() - start}
    return _Trained(gaussians, scene, TrainConfig(steps=args.steps, **_config(args)), about, draw)


def _duration(seconds: float) -> str:
    """A time as people say it."""
    if seconds < 90:  # noqa: PLR2004
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"  # noqa: PLR2004


def _steps(
    args: argparse.Namespace, run: Run, out: Path, snapshots: Callable[[int], float] = lambda _step: 0.0
) -> _Trained:
    """Train `run` with the lines and the checkpoints of the command; `snapshots` returns the seconds it took."""
    checkpoint = _Checkpoint(args, out, run)
    line: list[float] = []  # step and time of the last line; the first step loads the kernels, and does not count

    def progress(run: Run) -> None:
        now = time.perf_counter()
        if run.step % args.log_every == 0:
            loss = float(torch.stack(list(run.losses.values())).sum())
            text = f"step {run.step} of {run.steps}  loss {loss:.4f}  {len(run.gaussians):,} Gaussians"
            if line and run.step < run.steps:
                rate = (now - line[1]) / (run.step - line[0])
                text += f"  about {_duration(rate * (run.steps - run.step))} left"
            print(text, flush=True)
        if not line or run.step % args.log_every == 0:
            line[:] = run.step, now
        if run.step < run.steps:
            checkpoint.seconds += snapshots(run.step)
            checkpoint(time.perf_counter() - start - checkpoint.seconds)

    start = time.perf_counter()
    run.train(progress=progress)
    about = {
        "strategy": args.strategy,
        "absgrad": args.absgrad or args.strategy == "budget",
        "mip": args.mip,
        "resolution_schedule": args.resolution_schedule,
        "steps": run.steps,
        "resumed_at": checkpoint.resumed_at,
        "backend_reason": run.backend_reason,
        "train_seconds": _clock() - start - checkpoint.seconds + checkpoint.before,
    }
    return _Trained(run.gaussians, run.scene, run.config, about, checkpoint=checkpoint)


def _train(args: argparse.Namespace) -> None:
    protocol = get_protocol(args.protocol)
    _train_needs(args, protocol)
    full, name = _scene(args)
    scene = full.downscaled(args.downscale)
    if not protocol.implemented:
        msg = f"protocol {protocol.name!r} is only declared: {protocol.summary}"
        raise SystemExit(msg)
    train_ids, test_ids = _views(args, scene, protocol)
    train_scene = scene.subset(train_ids)
    out = Path(args.out)
    held = f"; the other {len(test_ids)} are held back to score the result (--all-photos trains on every photo)"
    print(f"training on {len(train_ids)} of {len(scene)} photos{held if test_ids else ''}")
    if (out / "result.json").exists():
        print(f"the result in {out} will be replaced")
    sys.stdout.flush()
    out.mkdir(parents=True, exist_ok=True)
    cuda = torch.device(args.device).type == "cuda"
    if args.recipe:
        _memory(cuda=cuda)
        trained = _follow(args, train_scene)
    else:
        kind: Any = Run
        run = kind(train_scene, strategy=_strategy(args), steps=args.steps, **_config(args))
        more: list[Any] = []
        _memory(cuda=cuda)
        trained = _steps(args, run, out, *more)
    memory = _memory(cuda=cuda)  # of training alone: LPIPS can need more than it
    gaussians, config = trained.gaussians, trained.config
    save(gaussians, out / "gaussians.ply")
    trained.scene.save_cameras(out / "cameras.json")  # for the viewer, and for renders that shall match the photos
    metrics: dict[str, float] = {}
    if test_ids:
        options = {} if trained.draw else {"backend": config.backend}
        test = scene.subset(test_ids)
        metrics = evaluate(trained.draw or gaussians, test, protocol=protocol.name, lpips=args.lpips, **options)
    result = {
        "scene": name,
        "protocol": protocol.name,
        "protocol_validated": protocol.validated,
        "images": None if args.synthetic else args.images,
        "image_size": scene.sizes[0],
        "views": train_ids if args.views else None,
        **trained.about,
        "metrics": metrics,
        "gaussians": len(gaussians),
        **memory,
        "evaluation_peak_memory_gb": _memory(cuda=cuda)["peak_memory_gb"],
        **_environment(config, cuda=cuda),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if trained.checkpoint is not None:
        trained.checkpoint.done()
    _tell(result, out, len(test_ids))


def _tell(result: dict[str, Any], out: Path, held: int) -> None:
    """The result in a few lines for a person; `result.json` has all of it."""
    print(f"\n{result['gaussians']:,} Gaussians after {_duration(result['train_seconds'])} of training")
    names = {"psnr": "PSNR {:.1f} dB", "ssim": "SSIM {:.2f}", "lpips": "LPIPS {:.2f} (this one: lower is better)"}
    scores = [names.get(name, name + " {:.4g}").format(value) for name, value in result["metrics"].items()]
    if scores:
        what = f"the {held} photos held back, compared with renders" if held else "the result"
        print(f"{what}: {', '.join(scores)}")
    if "psnr" in result["metrics"]:
        print("(higher is better; of our test scenes those full of leaves end near 22 dB, rooms at 30 to 33 dB)")
    print(f"the scene is in {out / 'gaussians.ply'}, all numbers are in {out / 'result.json'}")
    print(f"to look at the scene: camelsplat view {out / 'gaussians.ply'}")


def _refuse_other(args: argparse.Namespace, what: str, scene: str | None) -> None:
    """Stop if `what` lies in the output folder and is of another scene."""
    if scene in {None, _name(args)}:
        return
    if not args.synthetic and not Path(args.scene).is_dir():
        photo_folder(Path(args.scene))  # raises: a name that was mistyped is what to say first
    msg = f"{args.out} holds {what} of {scene}: give {_name(args)} a folder of its own with --out"
    raise SystemExit(msg)


def _train_unless_done(args: argparse.Namespace) -> None:
    """One run, unless its result is there and stays."""
    out = Path(args.out)
    saved = out / "checkpoint.pt"
    found = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else None
    if saved.exists():
        begun = torch.load(saved, map_location="cpu", weights_only=True, mmap=True)
        _refuse_other(args, "a stopped run", begun["state"].get("scene"))
    if found is not None and (args.synthetic or found.get("scene") != "synthetic"):  # a first try may be overwritten
        _refuse_other(args, "the result", found.get("scene"))
        if args.skip_done:
            return
        if args.resume and not saved.exists():
            print(f"{out} holds the result of a finished run: nothing to resume. Without --resume it is trained again")
            return
    try:
        _train(args)
    except KeyboardInterrupt as e:
        if saved.exists():
            msg = f"stopped; the same command with --resume goes on from {saved}"
        elif args.recipe:  # it has no checkpoints
            raise
        else:
            msg = "stopped, with no checkpoint to go on from: --checkpoint-every N makes them, --resume uses the last"
        raise KeyboardInterrupt(msg) from e


def _train_repeated(args: argparse.Namespace) -> None:
    """`--repeat N`: N runs with seeds seed, seed+1, ... into out/seed-<s>, and their spread in out/summary.json."""
    if args.repeat <= 1:
        _train_unless_done(args)
        return
    out = Path(args.out)
    results = []
    for k in range(args.repeat):
        run = copy.copy(args)
        run.seed = args.seed + k
        run.typed = {*args.typed, "seed"}
        run.out = str(out / f"seed-{run.seed}")
        _train_unless_done(run)
        results += load_results([Path(run.out) / "result.json"])
    summary = summarize(results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(format_summary(summary))


def _scenes(args: argparse.Namespace) -> None:
    """One recipe on several scenes: `train` per scene into out/<scene>, then out/table.json and out/table.md.

    Finished runs are kept, so a stopped queue is continued by the same command. A scene that fails is reported
    and, with `--keep-going`, the queue goes on: one bad scene does not leave the GPU idle for the rest of a night.
    """
    out = Path(args.out)
    names = [Path(scene).name for scene in args.scenes]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        msg = f"more than one scene is called {', '.join(twice)}: they would share a folder in {out}"
        raise SystemExit(msg)
    out.mkdir(parents=True, exist_ok=True)
    failed: dict[str, str] = {}
    runs: dict[str, list[dict]] = {}
    for scene in map(Path, args.scenes):
        target = out / scene.name
        command = ["train", str(scene), "--out", str(target), "--repeat", str(args.repeat), "--skip-done"]
        print(f"== {scene.name}", flush=True)
        try:
            _command([*command, *fill_flags(args.train_flags, scene)])
        except (Exception, SystemExit) as e:  # whatever stops one scene must not stop the queue
            if not args.keep_going:
                raise
            failed[scene.name] = repr(e)
            print(f"{scene.name} failed: {e!r}", flush=True)
        runs[scene.name] = load_results(
            sorted(target.glob("seed-*/result.json") if args.repeat > 1 else target.glob("result.json"))
        )
        table = scene_table(runs)
        text = format_table(table, args.metrics)
        if empty := [name for name, results in runs.items() if not results]:
            text += f"\n\nNo result, not in the mean: {', '.join(empty)}"
        (out / "table.json").write_text(json.dumps({"table": table, "failed": failed}, indent=2) + "\n")
        (out / "table.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


def _convert(args: argparse.Namespace) -> None:
    """Read a scene and write it in the format of the output suffix."""
    source, target = Path(args.input), Path(args.output)
    gaussians = load(source, device="cpu")
    print(f"writing {len(gaussians)} Gaussians to {target}", flush=True)  # a .sog of a million takes half a minute
    if args.antialiased and target.suffix in {".spz", ".sog"}:
        {".spz": save_spz, ".sog": save_sog}[target.suffix](gaussians, target, antialiased=True)
    else:
        save(gaussians, target)
    size = target.stat().st_size
    print(f"{size / 2**20:.2f} MiB ({size / source.stat().st_size:.1%} of the input)")


def _poses(args: argparse.Namespace) -> None:
    """Cameras and points of a folder of images, written as a COLMAP model to `<scene>/sparse/0`."""
    scene = Path(args.scene)
    result = reconstruct(
        photo_folder(scene, args.images),
        scene / args.sparse,
        matching=args.matching,
        mapper=args.mapper,
        camera_model=args.camera_model,
        shared_intrinsics=not args.per_image_intrinsics,
        undistorted=scene / "undistorted" if args.undistort else None,
        max_size=args.max_size,
    )
    total = len(result.registered) + len(result.missing)
    print(
        f"{len(result.registered)} of {total} cameras and {result.points} points in {scene / args.sparse}, "
        f"reprojection error {result.reprojection_error:.2f} px"
    )
    if result.missing:
        print(f"not placed, and not used in training: {', '.join(result.missing)}")
    if args.undistort:
        print(f"undistorted images with pinhole cameras: {scene / 'undistorted'}")


def _summary(args: argparse.Namespace) -> None:
    results = load_results(args.runs)
    if not results:
        msg = "no result.json found"
        raise SystemExit(msg)
    print(format_summary(summarize(results)))


def _check(args: argparse.Namespace) -> None:
    """`camelsplat check`: the report of `camelsplat.check`; exit code 1 if something that should work does not."""
    findings = check(train=not args.no_train)
    print(format_findings(findings))
    if any(f.state == "failed" for f in findings):
        raise SystemExit(1)


def _view(args: argparse.Namespace) -> None:
    """`camelsplat view`: the scene in the browser."""
    from camelsplat.view import view, wait  # noqa: PLC0415 - only this command needs it

    options = {"device": args.device, "backend": args.backend, "height": args.height}
    server = view(args.scene, host=args.host, port=args.port, **options, block=False)
    name = "localhost" if args.host == "127.0.0.1" else args.host
    print(f"camelsplat view: http://{name}:{server.get_port()} (Ctrl-C to stop)")
    wait(server)


def _protocols(_: argparse.Namespace) -> None:
    for p in PROTOCOLS.values():
        state = "validated" if p.validated else "implemented, not validated" if p.implemented else "declared"
        print(f"{p.name:12s} [{state}] {p.dataset}: {p.summary}")


def _scenes_parser(sub: argparse._SubParsersAction) -> None:
    """The `camelsplat scenes` command."""
    scenes = sub.add_parser(
        "scenes",
        help="train several scenes with one recipe, write their table: camelsplat scenes OUT SCENE... -- TRAIN FLAGS",
        description="Everything after `--` goes to `camelsplat train` for each scene; in it {name} is the scene "
        "directory's name and {number} the number in it (--seed {number}, --recipe recipes/{name}.py:tuned). "
        "Scenes that already have a result in OUT are kept, whatever the options.",
    )
    scenes.add_argument("out", help="output directory: one folder per scene, table.json and table.md")
    scenes.add_argument("scenes", nargs="+", help="scene directories")
    scenes.add_argument("--repeat", type=int, default=1, help="runs per scene, with seeds --seed upward")
    scenes.add_argument("--keep-going", action="store_true", help="go on with the next scene when one fails")
    scenes.add_argument("--metrics", nargs="+", help="columns of table.md (default: every quantity all scenes have)")
    scenes.set_defaults(run=_scenes, train_flags=[])


def _tool_parsers(sub: argparse._SubParsersAction) -> None:
    """The `summary`, `convert` and `poses` commands."""
    summary = sub.add_parser("summary", help="mean ± std of the results of repeated runs")
    summary.add_argument("runs", nargs="+", help="result.json files, or directories to search for them")
    summary.set_defaults(run=_summary)

    convert = sub.add_parser("convert", help="convert a scene between PLY, SPZ and SOG (by file suffix)")
    convert.add_argument("input", help="scene file, .ply, .spz or .sog")
    convert.add_argument("output", help="output file, .ply, .spz or .sog")
    convert.add_argument(
        "--antialiased", action="store_true", help="SPZ, SOG: mark the scene as trained with the 2D antialiasing filter"
    )
    convert.set_defaults(run=_convert)

    poses = sub.add_parser(
        "poses", help="cameras and a point cloud from photos alone, with COLMAP (needs camelsplat[poses])"
    )
    poses.add_argument("scene", help="a folder of photos, or a scene directory with an image folder")
    poses.add_argument("--images", default="images", help="image folder inside the scene directory")
    poses.add_argument("--sparse", default="sparse/0", help="where to write the COLMAP model, inside the scene")
    poses.add_argument(
        "--matching",
        default="exhaustive",
        choices=("exhaustive", "sequential"),
        help="compare all pairs of images, or only neighbours in name order (video frames)",
    )
    poses.add_argument(
        "--mapper",
        default="incremental",
        choices=("incremental", "global"),
        help="add one image after the other, or solve for all cameras at once",
    )
    poses.add_argument(
        "--camera-model",
        help="COLMAP camera model: PINHOLE for undistorted images (default: OPENCV, or SIMPLE_RADIAL with fewer than "
        "ten photos per camera)",
    )
    poses.add_argument(
        "--undistort",
        action="store_true",
        help="also write SCENE/undistorted, the same scene without lens distortion, which is the one to train on",
    )
    poses.add_argument(
        "--max-size",
        type=int,
        help="--undistort: scale images down to this longer side, in pixels (default: keep their size)",
    )
    poses.add_argument(
        "--per-image-intrinsics",
        action="store_true",
        help="one set of intrinsics per image (default: one for all if they have one size)",
    )
    poses.set_defaults(run=_poses)


def _option(read: Callable[[str], Any], what: str, good: Callable[[Any], bool]) -> Callable[[str], Any]:
    """A type for argparse that reads a text and says `what` it should be if it is something else."""

    def value(text: str) -> Any:  # noqa: ANN401
        try:
            if good(found := read(text)):
                return found
        except ValueError:
            pass
        msg = f"{text} is not {what}"
        raise argparse.ArgumentTypeError(msg)

    return value


_COUNT = _option(int, "a whole number from 1", lambda n: n >= 1)
_SHARE = _option(float, "a share, from 0 to below 1", lambda x: 0 <= x < 1)
_VIEWS = _option(lambda text: [int(n) for n in text.split(",")], "a list like 23,24,33", lambda views: min(views) >= 0)


def _common(command: argparse.ArgumentParser) -> argparse._ArgumentGroup:
    """Options of every command that opens a scene: the few most runs need, and the group `more options`, returned."""
    command.add_argument(
        "scene", nargs="?", help="a folder of photos, or a COLMAP scene directory (sparse/0 and an image folder)"
    )
    command.add_argument("--images", default="images", help="image folder inside the scene directory (images)")
    command.add_argument(
        "--strategy",
        choices=["budget", "classic", "mcmc"],
        help="how the scene grows. budget (default): to --budget Gaussians, placed where the image needs them; "
        "classic: the rule of the 3DGS paper, which finds its own number; mcmc: 3DGS-MCMC, to --budget",
    )
    command.add_argument(
        "--budget",
        type=_COUNT,
        metavar="N",
        help="budget, mcmc: Gaussians to end with (1000000; mcmc may end below in a short run)",
    )
    command.add_argument("--device", help="cuda or cpu (default: cuda, and an error if there is none)")
    command.add_argument("--synthetic", action="store_true", help="a small built-in scene instead of SCENE")
    more = command.add_argument_group("more options")
    more.add_argument("--downscale", type=_COUNT, default=1, help="read the images this many times smaller")
    more.add_argument(
        "--backend",
        default="auto",
        choices=["auto", *sorted(BACKENDS)],
        help="auto: the fused kernels on a CUDA device (cuda for options they lack), the reference tier elsewhere",
    )
    more.add_argument("--seed", type=int, default=0, help="seed of everything random (0)")
    more.add_argument(
        "--absgrad", action="store_true", help="classic: AbsGS absolute gradients (budget always has them)"
    )
    more.add_argument(
        "--dropout",
        type=_SHARE,
        metavar="SHARE",
        help="hide this share of the Gaussians at random at each step, such as 0.1, against overfitting (0)",
    )
    more.add_argument(
        "--grad-threshold",
        type=float,
        help="classic: densification threshold (0.0002; 0.0008 with --absgrad, as in gsplat)",
    )
    more.add_argument(
        "--sh-degree",
        type=int,
        default=3,
        choices=range(4),
        help="spherical harmonics of the view-dependent colour; 1 takes half the memory of 3, 0 is one colour",
    )
    more.add_argument("--mip", action="store_true", help="Mip-Splatting 2D and 3D filters (not on the fused tier)")
    more.add_argument("--pose-opt", action="store_true", help="refine the training cameras (not on the fused tier)")
    more.add_argument(
        "--appearance",
        choices=("affine", "bilateral"),
        help="per-image colour correction for exposure changes: one affine transform, or a bilateral grid of them",
    )
    more.add_argument(
        "--images-on",
        choices=["device", "host"],
        default="device",
        help="where the training images stay: GPU memory, or main memory for large photo sets (one upload per step)",
    )
    more.add_argument(
        "--resolution-schedule",
        type=float,
        metavar="FACTOR",
        help="DashGaussian: start at images FACTOR times smaller (e.g. 4), full size halfway through densification",
    )
    more.add_argument(
        "--resolution-until", type=int, metavar="STEP", help="--resolution-schedule: full size from this step"
    )
    more.add_argument(
        "--densify-stop",
        type=int,
        metavar="STEP",
        help="last step of densification (default 15000; budget: at most half the run; mcmc: 25000)",
    )
    more.add_argument(
        "--reset-every",
        type=int,
        metavar="STEPS",
        help="steps between two opacity resets, 0 for none (default 3000, budget 0)",
    )
    more.add_argument("--reset-opacity", type=float, help="opacities are capped at this by a reset (0.01)")
    more.add_argument("--deterministic", action="store_true", help="bit-identical runs (kernel tiers; slower)")
    return more


def _view_options(command: argparse.ArgumentParser, more: argparse._ArgumentGroup) -> None:
    """Which photos to train on."""
    command.add_argument(
        "--all-photos",
        action="store_true",
        help="train on every photo; otherwise every 8th is kept to score the result",
    )
    more.add_argument("--protocol", default="mipnerf360", choices=sorted(PROTOCOLS), help="how the result is scored")
    more.add_argument(
        "--views", type=_VIEWS, help="train on these views only, e.g. 23,24,33 (from 0, in the order of the names)"
    )


def _allocator() -> None:
    """Let PyTorch's CUDA allocator grow its blocks in place (`expandable_segments`), unless the user set it up.

    Densification replaces the scene's arrays by slightly larger ones thousands of times. The default allocator
    keeps a block for every size it has seen, so a training process ends up holding several times the memory it
    uses (measured on such a pattern: 6.9 GB held for 0.6 GB in use, 1.8 GB with this setting), which is what
    other jobs on the same GPU run out of. The setting is read when CUDA memory is first asked for.
    """
    if "PYTORCH_ALLOC_CONF" not in os.environ:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _add_view(sub: Any) -> None:  # noqa: ANN401 - the subparsers of argparse
    """The `view` command."""
    viewer = sub.add_parser("view", help="look at a trained scene in the browser (needs camelsplat[view])")
    viewer.add_argument("scene", help="scene file, .ply, .spz or .sog")
    viewer.add_argument("--port", type=int, default=8080, help="port of the page")
    viewer.add_argument(
        "--host", default="127.0.0.1", help="who can open it: this machine (default), or 0.0.0.0 for the whole network"
    )
    viewer.add_argument("--device", help="torch device (default: cuda if there is one)")
    viewer.add_argument("--backend", default="auto", choices=["auto", *sorted(BACKENDS)])
    viewer.add_argument("--height", type=int, default=720, help="height of the rendered images at the start")
    viewer.set_defaults(run=_view)


def _train_parser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """The `train` and `bench` commands."""
    train = sub.add_parser("train", usage="camelsplat train SCENE [options]", help="train a scene and score it")
    train.add_argument("--out", default="out", help="output directory (out)")
    train.add_argument("--steps", type=_COUNT, default=30_000, help="training steps (30000)")
    more = _common(train)
    _view_options(train, more)
    more.add_argument("--log-every", type=_COUNT, default=100, metavar="STEPS", help="steps between two lines (100)")
    more.add_argument("--lpips", action="store_true", help="also compute LPIPS (needs camelsplat[lpips])")
    more.add_argument("--repeat", type=int, default=1, help="this many runs, seeds --seed upward; writes their spread")
    more.add_argument("--skip-done", action="store_true", help="keep runs whose result.json exists")
    more.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        metavar="STEPS",
        help="every STEPS steps write the state of the run to OUT/checkpoint.pt (removed when the run is finished)",
    )
    more.add_argument(
        "--resume",
        action="store_true",
        help="continue from OUT/checkpoint.pt if it is there; the scene and the other flags must be those of that run",
    )
    train.add_argument(
        "--recipe",
        metavar="FILE.py:NAME",
        help="train by a function of your own instead, NAME(scene, **options) -> Gaussians: file.py:name or "
        "package:name, with arguments as 'file.py:name(weight=0.1)'. It gets the options that are given here",
    )
    train.set_defaults(run=_train_repeated)

    bench = sub.add_parser(
        "bench",
        usage="camelsplat bench SCENE [options]",
        help="measure training steps/s, render frames/s and peak memory",
    )
    _common(bench)
    bench.add_argument("--warmup", type=int, default=1000, help="training steps before the measurement")
    bench.add_argument("--steps", type=_COUNT, default=1000, help="measured training steps")
    bench.add_argument("--frames", type=int, default=200, help="measured renders (cycling through the views)")
    bench.add_argument("--out", help="also write the result to this JSON file")
    bench.set_defaults(run=_bench)
    return train


def _fill_in(args: argparse.Namespace) -> None:
    """What was left open of a command that trains, and whether its options go together."""
    args.strategy = args.strategy or "budget"
    if getattr(args, "recipe", None):
        _recipe_settings(args)
    else:
        _strategy_needs(args)
    args.quiet_budget = args.synthetic and args.budget is None  # nobody asked for what the small scene cannot reach
    args.budget = args.budget or 1_000_000
    args.device = args.device or _device(args)


def _sentence(error: Exception) -> str | None:
    """What an error is in one line, or None if it needs its traceback.

    What camelSplat raises itself is a sentence, and so is a file that cannot be read or written. Everything else is a
    bug, and what a recipe runs into is for the person who writes it.
    """
    frames = traceback.extract_tb(error.__traceback__)
    if any(frame.name == _follow.__name__ for frame in frames):
        return None
    if isinstance(error, OSError):
        return f"{error.strerror}: {error.filename}" if error.filename else str(error)
    ours = Path(__file__).parent in Path(frames[-1].filename).parents
    return str(error) if ours and (frames[-1].line or "").startswith("raise") else None


def main(argv: list[str] | None = None) -> None:
    """Entry point of the `camelsplat` command."""
    try:
        _command(sys.argv[1:] if argv is None else list(argv))
    except KeyboardInterrupt as e:
        sys.stderr.write(f"{str(e) or 'stopped'}\n")
        raise SystemExit(130) from None  # as a shell reports Ctrl-C


def _command(argv: list[str]) -> None:
    """Read the command line and do what it says; expected errors end it with one line."""
    _allocator()
    logging.basicConfig(format="%(message)s")
    logging.getLogger("camelsplat").setLevel(logging.INFO)  # the tier that was chosen says so
    parser = argparse.ArgumentParser(prog="camelsplat", description="Gaussian splatting: train and evaluate.")
    sub = parser.add_subparsers(required=True)

    train = _train_parser(sub)
    _scenes_parser(sub)
    _tool_parsers(sub)
    _add_view(sub)
    doctor = sub.add_parser("check", help="what works on this machine: GPU, kernels, optional packages, a short run")
    doctor.add_argument("--no-train", action="store_true", help="only look, do not train the built-in scene")
    doctor.set_defaults(run=_check)

    protocols = sub.add_parser("protocols", help="list the evaluation protocols")
    protocols.set_defaults(run=_protocols)

    train_flags: list[str] = []
    if argv[:1] == ["scenes"] and "--" in argv:
        at = argv.index("--")
        argv, train_flags = argv[:at], argv[at + 1 :]
    args, unknown = parser.parse_known_args(argv)
    command = next(sub.choices[word] for word in argv if word in sub.choices)
    if unknown:
        command.error(f"unrecognized arguments: {' '.join(unknown)}")
    if args.run is _scenes:
        args.train_flags = train_flags
    if args.run is _train_repeated:
        for option in train._actions:  # noqa: SLF001 - what was typed is what is left without the defaults
            option.default = argparse.SUPPRESS
        args.typed = vars(parser.parse_args(argv)).keys() if args.recipe else ()
    if hasattr(args, "synthetic"):
        if args.scene is None and not args.synthetic:
            command.error("give a scene directory or --synthetic")
        _fill_in(args)
    try:
        resolve_device(getattr(args, "device", None) or "cpu")
        args.run(args)
    except Exception as e:
        if (sentence := _sentence(e)) is None:
            raise
        raise SystemExit(sentence) from e


if __name__ == "__main__":
    main()

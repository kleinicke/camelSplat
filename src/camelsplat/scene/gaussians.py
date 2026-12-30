"""A set of Gaussians with named, typed attributes, and the one operation that reorders it.

Everything that changes the number of primitives (prune, clone, split, relocate, a rule of your own that deletes
Gaussians in free space) is a `remap`: "the new set is these rows of the old one". Parameters, the optimiser state
and every per-primitive buffer follow the same index, so a new attribute or statistic works with every strategy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from camelsplat.render import resolve_device

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

ACTIVATIONS: dict[str, Callable[[Tensor], Tensor]] = {
    "identity": lambda x: x,
    "exp": torch.exp,
    "sigmoid": torch.sigmoid,
}
INVERSES: dict[str, Callable[[Tensor], Tensor]] = {
    "identity": lambda x: x,
    "exp": lambda x: x.clamp_min(1e-12).log(),
    "sigmoid": lambda x: torch.logit(x, eps=1e-6),
}


@dataclass(frozen=True)
class Attribute:
    """One per-primitive attribute.

    Attributes:
        name: Key in `Gaussians.params`.
        shape: Shape per primitive, e.g. `(3,)`; `-1` marks a size fixed at creation (the SH coefficient count).
        lr: Learning rate of its optimiser group.
        activation: Name in `ACTIVATIONS`, applied by `Gaussians.get`.
    """

    name: str
    shape: tuple[int, ...]
    lr: float
    activation: str = "identity"


# The attributes of vanilla 3DGS (Kerbl et al. 2023). The paper gives no learning rates: these are those of gsplat's
# `simple_trainer.py` (Apache-2.0). The means' rate is multiplied by the scene extent and decayed by the
# trainer.
SCHEMA_3DGS: tuple[Attribute, ...] = (
    Attribute("means", (3,), 1.6e-4),
    Attribute("scales", (3,), 5e-3, "exp"),
    Attribute("quats", (4,), 1e-3),
    Attribute("opacities", (), 5e-2, "sigmoid"),
    Attribute("sh0", (1, 3), 2.5e-3),
    Attribute("shN", (-1, 3), 2.5e-3 / 20),
)


class Params(Mapping[str, torch.nn.Parameter]):
    """The raw parameters by name, up to date whenever they are read.

    The fused tier postpones the updates of colours that are out of view; reading `sh0` or `shN` applies them first.

    Attributes:
        raw: The parameters as they are stored; the same dictionary for as long as the set exists.
        settle: What applies the postponed updates, if a run postpones any.
    """

    def __init__(self, raw: dict[str, torch.nn.Parameter]) -> None:
        """Wrap the parameters."""
        self.raw = raw
        self.settle: Callable[[], None] | None = None

    def __getitem__(self, name: str) -> torch.nn.Parameter:
        """One parameter `[N, *shape]`."""
        if self.settle is not None and name in {"sh0", "shN"}:
            self.settle()
        return self.raw[name]

    def __iter__(self) -> Iterator[str]:
        """The names."""
        return iter(self.raw)

    def __len__(self) -> int:
        """How many there are."""
        return len(self.raw)

    def __contains__(self, name: object) -> bool:
        """Whether there is one of this name; reads none."""
        return name in self.raw


class EmptyError(ValueError):
    """No Gaussian would be left."""


class Gaussians:
    """Per-primitive parameters (raw, before activation) and buffers that share the first dimension.

    `get` and `set` have the units that are rendered: lengths, opacities in `[0, 1]`. An optimiser from `optimizer`
    follows every change of the set.

    Attributes:
        schema: The attributes, in optimiser-group order.
        params: Raw parameters by name, each `[N, *shape]`.
        buffers: Per-primitive state without gradient (densification statistics, tags of your own), each `[N, ...]`.
            Remapped together with the parameters; rows of new primitives are zero.
        on_change: Callbacks run right before the set changes outside of the optimiser: with `None` before
            `remap`, with the attribute name before `assign`. For code that keeps per-row state of its own.
        optimizers: Those made by `optimizer`.
    """

    def __init__(self, params: Mapping[str, Tensor], schema: tuple[Attribute, ...] = SCHEMA_3DGS) -> None:
        """Copy raw parameter tensors: those of the schema, all of them and no others (`add` takes one of your own)."""
        names = [a.name for a in schema]
        missing, unknown = [n for n in names if n not in params], [n for n in params if n not in names]
        if missing or unknown:
            msg = f"missing attributes: {missing}" if missing else f"{unknown} are not in the schema: `add` them after"
            raise ValueError(msg)
        n = len(params[schema[0].name])
        for a in schema:
            got = tuple(params[a.name].shape)
            want = (n, *a.shape)
            if len(got) != len(want) or any(w not in (-1, g) for g, w in zip(got, want, strict=True)):
                msg = f"attribute {a.name!r}: expected shape {want}, got {got}"
                raise ValueError(msg)
        self.schema = schema
        rows = {a.name: params[a.name].detach().clone(memory_format=torch.contiguous_format) for a in schema}
        self.params = Params(
            {name: torch.nn.Parameter(value) for name, value in rows.items()}
        )  # kernels read row by row
        self.buffers: dict[str, Tensor] = {}
        self.on_change: list[Callable[[str | None], None]] = []
        self.optimizers: list[torch.optim.Adam] = []

    def __repr__(self) -> str:
        """How many there are, of what, and where."""
        return f"<{len(self)} Gaussians on {self.device}: {', '.join(self.params)}>"

    def __getstate__(self) -> dict[str, object]:
        """For `torch.save`: a copy, which neither a run nor an optimiser holds on to."""
        return vars(self.copy())

    def __len__(self) -> int:
        """Number of primitives."""
        return len(self.params.raw[self.schema[0].name])

    @property
    def device(self) -> torch.device:
        """Device of the parameters."""
        return self.params.raw[self.schema[0].name].device

    def _activation(self, name: str) -> str:
        for attribute in self.schema:
            if attribute.name == name:
                return attribute.activation
        msg = f"no attribute {name!r}; there are {', '.join(self.params)}"
        raise KeyError(msg)

    def get(self, name: str) -> Tensor:
        """Values of an attribute as they are rendered: positive scales, opacities in `[0, 1]`.

        For scales and opacities this is a new tensor: writing into it changes nothing, `set` does.
        """
        return ACTIVATIONS[self._activation(name)](self.params[name])

    def set(self, name: str, value: Tensor | float, rows: Tensor | None = None) -> None:
        """Write values of an attribute, in the units of `get`, for all primitives or for `rows` (index or mask).

        The optimiser's momentum of what is written starts again, or it would go on moving as before.
        """
        raw = INVERSES[self._activation(name)](torch.as_tensor(value).detach().to(self.params.raw[name]))
        self.assign(name, raw, rows=rows)

    def add(self, name: str, raw: Tensor, *, lr: float) -> None:
        """Give every primitive one more learned attribute `raw` `[N, ...]`, for a loss of your own to use.

        It is trained at the rate `lr` and follows the set like every other. No renderer reads it.
        """
        if name in self.params or len(raw) != len(self):
            msg = f"add({name!r}) needs a name not among {list(self.params)} and {len(self)} rows, got {len(raw)}"
            raise ValueError(msg)
        self.schema += (Attribute(name, tuple(raw.shape[1:]), lr),)
        param = self.params.raw[name] = torch.nn.Parameter(raw.detach().clone().to(self.device))
        for optimizer in self.optimizers:
            optimizer.add_param_group({"params": [param], "lr": lr, "name": name})

    def copy(self) -> Gaussians:
        """A set of its own with the same values; no optimiser knows it."""
        new = Gaussians(self.params, self.schema)
        new.buffers = {k: v.clone() for k, v in self.buffers.items()}
        return new

    def to(self, device: torch.device | str) -> Gaussians:
        """Move parameters and buffers in place (before the optimiser is created)."""
        self.params.raw.update({k: torch.nn.Parameter(v.detach().to(device)) for k, v in self.params.items()})
        self.buffers = {k: v.to(device) for k, v in self.buffers.items()}
        return self

    def optimizer(
        self, *, lr_scale: Mapping[str, float] | None = None, eps: float = 1e-15, fused: bool = False
    ) -> torch.optim.Adam:
        """Adam with one group per attribute, named after it (`eps` as in gsplat's trainer).

        `fused` runs PyTorch's single-kernel update: the same steps, several times faster on a GPU.
        """
        scale = lr_scale or {}
        groups = [
            {"params": [self.params.raw[a.name]], "lr": a.lr * scale.get(a.name, 1.0), "name": a.name}
            for a in self.schema
        ]
        self.optimizers.append(torch.optim.Adam(groups, lr=0.0, eps=eps, fused=fused or None))
        return self.optimizers[-1]

    def checked(self, rows: Tensor) -> Tensor:
        """`rows` if it is an index `[M]` or a mask `[N]`; by its shape and type, so that nothing waits for the GPU."""
        rows = torch.as_tensor(rows)
        mask = rows.dtype == torch.bool and rows.shape == (len(self),)
        if not mask and not (rows.dtype in {torch.int64, torch.int32} and rows.dim() == 1):
            got = f"{rows.dtype} {list(rows.shape)}"
            msg = f"rows are an index [M] of integers or a mask [{len(self)}] of bools, not {got}"
            raise ValueError(msg)
        return rows

    @torch.no_grad()
    def remap(self, index: Tensor, fresh: Tensor | None = None) -> None:
        """Replace the set by rows `index` of itself.

        Args:
            index: Row of the old set for every new primitive `[M]`, int64. Rows may repeat (clone, split) or be
                left out (prune). Or a mask `[N]` of the rows to keep.
            fresh: `[M]` bool, true for rows that are new primitives: their Adam moments and buffers start at zero.
                Rows that only moved keep both.

        Raises:
            EmptyError: No primitive would be left.
        """
        index = torch.arange(len(self), device=self.device)[self.checked(index)]  # rows, also of a mask
        if not len(index):
            msg = "no Gaussian would be left"
            raise EmptyError(msg)
        for callback in self.on_change:
            callback(None)
        new = {k: torch.nn.Parameter(v.detach()[index]) for k, v in self.params.raw.items()}
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                old = group["params"][0]
                param = new[group["name"]]
                state = optimizer.state.pop(old, None)
                if state:
                    for key in ("exp_avg", "exp_avg_sq"):
                        moment = state[key][index]
                        if fresh is not None:
                            moment[fresh] = 0
                        state[key] = moment
                    optimizer.state[param] = state
                group["params"] = [param]
        self.params.raw.update(new)
        for key, value in self.buffers.items():
            moved = value[index]
            if fresh is not None:
                moved[fresh] = 0
            self.buffers[key] = moved

    @torch.no_grad()
    def assign(self, name: str, value: Tensor, *, rows: Tensor | None = None) -> None:
        """Overwrite raw values of one attribute in place and zero their Adam moments; `set` takes rendered units.

        Args:
            name: Attribute name.
            value: New raw values, for all primitives or for `rows`.
            rows: Index or mask of the primitives to write; all if omitted.
        """
        where = slice(None) if rows is None else self.checked(rows)
        for callback in self.on_change:
            callback(name)
        param = self.params.raw[name]
        param[where] = value
        for state in filter(None, (optimizer.state.get(param) for optimizer in self.optimizers)):
            state["exp_avg"][where] = 0
            state["exp_avg_sq"][where] = 0

    def prune(self, drop: Tensor) -> int:
        """Remove the primitives at `drop` (index or mask); returns how many were removed."""
        before = len(self)
        keep = torch.ones(before, dtype=torch.bool, device=self.device)
        keep[self.checked(drop)] = False
        self.remap(torch.nonzero(keep).squeeze(-1))
        return before - len(self)


def double(x: Tensor) -> Tensor:
    """`x` in 64 bits; on the CPU if it comes from an Apple GPU, which has no such numbers."""
    return x.to("cpu" if x.device.type == "mps" else x.device, torch.float64)


def curve_order(means: Tensor) -> Tensor:
    """The rows `[N]` along a Morton (Z) curve through the points `[N, 3]`: neighbours in space come close in memory.

    A GPU reads such a set faster: training a million Gaussians takes a tenth less time (garden, room and bicycle of
    Mip-NeRF 360 on an RTX 5060 Ti). Space is contracted around the median, so that a few points far away do not make
    the cells coarse everywhere else.
    """
    if not len(means):
        return means.new_empty(0, dtype=torch.long)
    means = means.detach()
    away = means - means.median(0).values
    away = away / (4 * away.abs().median(0).values).clamp_min(1e-12)
    cells = ((away / (1 + away.abs()) + 1) / 2 * (2**20 - 1)).long()  # 20 bits for each axis
    code = torch.zeros(len(means), dtype=torch.long, device=means.device)
    for bit in range(20):
        for axis in range(3):
            code |= ((cells[:, axis] >> bit) & 1) << (3 * bit + axis)
    return code.argsort(stable=True)


def knn_mean_distance(points: Tensor, k: int = 3, box: int = 64, budget: int = 1 << 24) -> Tensor:
    """Root mean square distance of each point to its `k` nearest neighbours `[N]`, exact.

    The root mean square as in gsplat's trainer, where the 3DGS paper takes the mean. The points are sorted into boxes
    of equal number, `box` or a little more; each point looks into the nearest boxes, until the next one is farther
    away than the neighbours it has. garden's 138,766 points take 0.18 s on an RTX 4070, where comparing all pairs took
    55 s. At most about `budget` distances from a point to a box are in memory at once.
    """
    n, device = len(points), points.device
    k, depth = min(k, n - 1), max(n // box, 1).bit_length() - 1
    size = -(-n >> depth)  # points in a box; the last boxes are filled up with a point at infinity
    boxes = torch.arange(size << depth, device=device).clamp_max(n)
    padded = torch.cat([points, points.new_full((1, 3), torch.inf)])
    for level in range(depth):  # halve every box across its longest side
        boxes = boxes.view(1 << level, -1)
        inside = padded[boxes]
        side = inside.masked_fill(inside.isinf(), -torch.inf).amax(dim=1) - inside.amin(dim=1)
        across = inside.gather(2, side.argmax(dim=-1)[:, None, None].expand(-1, inside.shape[1], 1)).squeeze(-1)
        boxes = boxes.gather(1, across.argsort(dim=1))
    boxes = boxes.view(1 << depth, size)
    inside = padded[boxes]
    low, high = inside.amin(dim=1), inside.masked_fill(inside.isinf(), -torch.inf).amax(dim=1)
    out = []
    for rows in torch.arange(n, device=device).split(max(1, budget // len(boxes))):
        here = points[rows, None]
        outside = (low - here).clamp_min(0) + (here - high).clamp_min(0)
        away, order = outside.square().sum(dim=-1).sqrt().sort(dim=1)
        near = here.new_full((len(rows), k), torch.inf)
        active = torch.arange(len(rows), device=device)
        for visit in range(len(boxes)):
            other = boxes[order[active, visit]]
            dist = (padded[other] - here[active]).square().sum(dim=-1).sqrt()
            dist = dist.masked_fill((other == rows[active, None]) | (other == n), torch.inf)
            near[active] = torch.cat([near[active], dist], dim=1).topk(k, largest=False).values
            if visit + 1 == len(boxes):
                break
            active = active[near[active].amax(dim=1) > away[active, visit + 1]] if k else active[:0]
            if len(active) == 0:
                break
        out.append(near.square().mean(dim=-1).sqrt())
    return torch.cat(out)


def from_points(
    points: Tensor,
    colors: Tensor,
    *,
    sh_degree: int = 3,
    opacity: float = 0.1,
    scale: Tensor | None = None,
    device: torch.device | str = "auto",
) -> Gaussians:
    """Vanilla 3DGS initialisation from a point cloud (Kerbl et al. 2023, section 5.1; opacity as in gsplat's trainer).

    Isotropic Gaussians with the root mean square distance to the three nearest points as scale, opacity 0.1, identity
    rotation, and the point colour as the constant SH term. Works for any point cloud with colours.

    Args:
        points: Positions `[N, 3]`.
        colors: RGB in `[0, 1]` `[N, 3]`.
        sh_degree: Highest SH degree the scene will use.
        opacity: Initial opacity.
        scale: Initial scale per point `[N]`; computed from the neighbours if omitted.
        device: Where the Gaussians are made; `"auto"` is CUDA if there is a GPU, else the CPU.
    """
    n, points = len(points), points.to(resolve_device(device))
    colors = colors.to(points)
    if scale is None:
        scale = knn_mean_distance(points).clamp_min(1e-7)
    quats = torch.zeros(n, 4, dtype=points.dtype, device=points.device)
    quats[:, 0] = 1.0
    scales = scale.to(points).log()[:, None].repeat(1, 3)
    schema = SCHEMA_3DGS
    sh0 = (colors - 0.5) / 0.28209479177387814  # inverse of `C0 * sh0 + 0.5`
    return Gaussians(
        {
            "means": points,
            "scales": scales,
            "quats": quats,
            "opacities": torch.logit(torch.full((n,), opacity, dtype=points.dtype, device=points.device)),
            "sh0": sh0[:, None, :],
            "shN": torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3, dtype=points.dtype, device=points.device),
        },
        schema,
    )

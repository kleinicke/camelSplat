"""A nerfstudio method, `camelsplat`: splatfacto, with every render going through camelSplat's renderer.

    pip install camelsplat nerfstudio
    ns-train camelsplat --data my-scene

nerfstudio finds the method through the `nerfstudio.method_configs` entry point. The configuration, the optimisers
and gsplat's densification strategy stay splatfacto's; only `rasterization()` is swapped for
`camelsplat.compat.gsplat.rasterization`, and only inside renders of this model, so `ns-train splatfacto` in the same
process keeps gsplat's renderer. An option of splatfacto that camelSplat does not cover raises instead of falling back.
"""

from __future__ import annotations

import copy
import dataclasses
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from nerfstudio.models import splatfacto
from nerfstudio.plugins.types import MethodSpecification

from camelsplat.compat.gsplat import rasterization

if TYPE_CHECKING:
    from nerfstudio.engine.trainer import TrainerConfig

_active: ContextVar[bool] = ContextVar("camelsplat_active", default=False)


def _dispatch(original: Any) -> Any:  # noqa: ANN401 - gsplat's rasterization, whatever its version
    """In place of splatfacto's `rasterization`: camelSplat's inside a render of `CamelsplatModel`, else `original`."""

    def render(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        return (rasterization if _active.get() else original)(*args, **kwargs)

    render.camelsplat_original = original  # ty: ignore[unresolved-attribute]
    return render


class CamelsplatModel(splatfacto.SplatfactoModel):
    """splatfacto rendering through camelSplat."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        """Route splatfacto's `rasterization` through `_dispatch` (once per process), then build splatfacto."""
        if not hasattr(splatfacto.rasterization, "camelsplat_original"):
            splatfacto.rasterization = _dispatch(splatfacto.rasterization)
        super().__init__(*args, **kwargs)

    def get_outputs(self, camera: Any) -> dict[str, Any]:  # noqa: ANN401 - a nerfstudio Cameras
        """Render as splatfacto does, rasterised by camelSplat.

        The switch is a context variable, not a module attribute, because the viewer renders from another thread.
        """
        token = _active.set(True)
        try:
            return super().get_outputs(camera)
        finally:
            _active.reset(token)


@dataclasses.dataclass
class CamelsplatModelConfig(splatfacto.SplatfactoModelConfig):
    """splatfacto's configuration, building a `CamelsplatModel`."""

    _target: type = dataclasses.field(default_factory=lambda: CamelsplatModel)


def _config() -> TrainerConfig:
    # nerfstudio's method list loads the plugins while it is being imported, after splatfacto's entry exists.
    from nerfstudio.configs.method_configs import method_configs  # noqa: PLC0415

    config = copy.deepcopy(method_configs["splatfacto"])
    config.method_name = "camelsplat"
    model = config.pipeline.model
    fields = {f.name: getattr(model, f.name) for f in dataclasses.fields(model) if f.init and f.name != "_target"}
    config.pipeline.model = CamelsplatModelConfig(**fields)
    return config


def __getattr__(name: str) -> MethodSpecification:
    """`camelsplat_method`, the entry point, built on first use.

    Built lazily so that importing this module does not import nerfstudio's method list, which loads this entry
    point while it is being imported itself.
    """
    if name != "camelsplat_method":
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    spec = MethodSpecification(config=_config(), description="splatfacto on camelSplat's renderer")
    globals()[name] = spec
    return spec

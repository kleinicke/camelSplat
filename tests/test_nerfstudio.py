"""The nerfstudio method: registered as `camelsplat`, renders through camelSplat only inside its own model."""

import warnings

import pytest

from camelsplat.compat.gsplat import rasterization

with warnings.catch_warnings():  # nerfstudio's own imports warn about deprecated APIs of its dependencies
    warnings.simplefilter("ignore")
    splatfacto = pytest.importorskip("nerfstudio.models.splatfacto")
    from camelsplat.compat import nerfstudio as plugin


def test_method_is_splatfacto_with_our_model() -> None:
    with warnings.catch_warnings():  # the first use imports nerfstudio's method list
        warnings.simplefilter("ignore")
        config = plugin.camelsplat_method.config
    assert config.method_name == "camelsplat"
    assert config.pipeline.model._target is plugin.CamelsplatModel
    assert isinstance(config.pipeline.model, splatfacto.SplatfactoModelConfig)


def test_dispatch_only_inside_the_model() -> None:
    calls = []
    render = plugin._dispatch(lambda *_, **__: calls.append("gsplat"))
    render()
    assert calls == ["gsplat"]
    token = plugin._active.set(True)
    try:
        with pytest.raises(TypeError):  # camelSplat's rasterization, which needs its arguments
            render()
    finally:
        plugin._active.reset(token)
    assert render.camelsplat_original is not rasterization

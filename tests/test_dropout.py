"""Hidden Gaussians: hidden in the render only, another draw at each step, and the correction after the last one."""

from pathlib import Path

import pytest
import torch

from camelsplat import Run, image_loss
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.train.dropout import Dropout


def test_hidden_from_the_render_and_nowhere_else() -> None:
    scene, _ = synthetic_scene(n_gaussians=500, n_views=4, size=32)
    run = Run(scene, strategy=None, steps=10, sh_degree=0, dropout=0.3)
    opacities, count, drawn = run.gaussians.params["opacities"], len(run.gaussians), []
    for view in run.views():
        before = opacities.detach().clone()
        out = run.render(view)
        assert torch.equal(run.render(view).image, out.image)  # one draw per step
        with torch.no_grad():
            assert not torch.equal(run.render(view).image, out.image)  # a look at the scene shows all of it
        assert torch.equal(run.gaussians.params["opacities"], before)
        assert out.max_weight is not None
        drawn.append(int(out.max_weight.eq(0).sum()))
        run.update(image_loss(out.image, view.image))
        assert int((opacities < -10).sum()) == 0
        if run.step == 5:
            break
    assert len(set(drawn)) > 1  # another draw at each step
    assert all(0.2 * count < n for n in drawn)


def test_a_checkpoint_from_the_middle_of_a_step_has_its_draw(tmp_path: Path) -> None:
    scene, _ = synthetic_scene(n_gaussians=60, n_views=4, size=16)
    whole, resumed = (Run(scene, strategy=None, steps=6, sh_degree=0, dropout=0.3) for _ in range(2))
    for view in whole.views():
        out = whole.render(view)
        if whole.step == 3:
            whole.save(tmp_path / "run.pt")
        whole.update(image_loss(out.image, view.image))
    resumed.render(next(resumed.views()))  # a draw that ends with the load
    resumed.load(tmp_path / "run.pt")
    resumed.train()
    for name, value in whole.gaussians.params.items():
        assert torch.equal(resumed.gaussians.params[name], value), name


def test_opacities_are_scaled_after_the_last_step() -> None:
    dropout, logits = Dropout(0.25), torch.linspace(-3, 3, 20)
    before = logits.sigmoid()
    dropout.after_step(logits, last=False)
    assert torch.equal(logits.sigmoid(), before)
    dropout.after_step(logits, last=True)
    assert torch.allclose(logits.sigmoid(), 0.75 * before, atol=1e-5)


def test_a_loss_on_the_opacities_sees_the_true_ones() -> None:
    dropout, logits = Dropout(0.5), torch.nn.Parameter(torch.linspace(-3, 3, 20))
    shown = dropout.shown(logits)
    assert int((shown == -15).sum()) > 0
    (shown.sum() + 2 * logits.sum()).backward()
    dropout.merge_gradient(logits)
    assert logits.grad is not None
    assert torch.equal(logits.grad, torch.full((20,), 3.0))


@pytest.mark.parametrize("share", [1.0, -0.1])
def test_the_share_is_checked(share: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        Run(synthetic_scene(size=16)[0], dropout=share)

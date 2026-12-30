"""The Gaussians container: schema checks and the remap primitive."""

from pathlib import Path

import pytest
import torch

from camelsplat import Run, strategies
from camelsplat.data.synthetic import synthetic_scene
from camelsplat.scene.gaussians import EmptyError, Gaussians, curve_order, from_points, knn_mean_distance


def _gaussians(n: int = 6) -> Gaussians:
    g = torch.Generator().manual_seed(0)
    return from_points(torch.rand(n, 3, generator=g), torch.rand(n, 3, generator=g), sh_degree=1)


def test_from_points_initialisation() -> None:
    points = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    g = from_points(points, torch.full((4, 3), 0.5), sh_degree=2)
    assert len(g) == 4
    assert g.params["shN"].shape == (4, 8, 3)
    assert torch.allclose(g.get("opacities"), torch.full((4,), 0.1))
    assert torch.allclose(g.get("scales")[0], torch.ones(3))  # three neighbours at distance 1
    assert torch.allclose(g.params["sh0"], torch.zeros(4, 1, 3))


def test_neighbour_distances_far_from_the_origin() -> None:
    """Coordinates of a map frame: the distances are the same as at the origin."""
    points = torch.rand(400, 3, generator=torch.Generator().manual_seed(0))
    offset = torch.tensor([4096.0, -2048.0, 512.0])
    moved = points + offset
    expected = knn_mean_distance(moved - offset)
    assert torch.allclose(knn_mean_distance(moved), expected, rtol=1e-3)


def _clouds() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    some = torch.rand(1000, 3, generator=g)
    far = torch.cat([some[:400] * 1e-3, some[400:800] * 1e-3 + 1e3])
    spread = torch.cat([some[:500], 1e4 * torch.randn(20, 3, generator=g)])
    counts = {str(n): some[:n] for n in (2, 3, 4, 127, 129, 1000)}
    shapes = {
        "line": some[:, :1] * torch.ones(3),
        "plane": some * torch.tensor([0.0, 1.0, 1.0]),
        "float64": some.double(),
    }
    same = {"duplicates": some[:100].repeat(5, 1), "all the same": torch.ones(300, 3)}
    return counts | shapes | same | {"two far clusters": far, "outliers": spread}


@pytest.mark.parametrize("name", _clouds())
def test_neighbour_distances_are_those_of_all_pairs(name: str) -> None:
    points = _clouds()[name]
    pairs = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist").fill_diagonal_(torch.inf)
    nearest = pairs.topk(min(3, len(points) - 1), largest=False).values
    expected = nearest.square().mean(dim=-1).sqrt()
    for sizes in ({}, {"box": 4, "budget": 1000}):  # few points in many boxes, looked up in parts
        found = knn_mean_distance(points, **sizes)
        assert found.dtype == points.dtype
        assert torch.allclose(found, expected, rtol=1e-6, atol=0.0)


def test_schema_is_checked() -> None:
    g = _gaussians()
    params = {k: v.detach() for k, v in g.params.items()}
    with pytest.raises(ValueError, match="missing attributes"):
        Gaussians({k: v for k, v in params.items() if k != "quats"})
    with pytest.raises(ValueError, match="quats"):
        Gaussians(params | {"quats": params["quats"][:, :3]})


def test_remap_moves_parameters_optimizer_state_and_buffers() -> None:
    g = _gaussians()
    opt = g.optimizer()
    torch.stack([p.sum() for p in g.params.values()]).sum().backward()
    opt.step()
    g.buffers["tag"] = torch.arange(6.0)
    means = g.params["means"].detach().clone()
    moment = opt.state[g.params["means"]]["exp_avg"].clone()
    assert moment.abs().sum() > 0

    index = torch.tensor([5, 2, 2, 0])
    fresh = torch.tensor([False, False, True, False])
    g.remap(index, fresh=fresh)

    assert len(g) == 4
    assert torch.equal(g.params["means"], means[index])
    state = opt.state[g.params["means"]]
    assert torch.equal(state["exp_avg"][[0, 1, 3]], moment[[5, 2, 0]])
    assert state["exp_avg"][2].abs().sum() == 0
    assert state["exp_avg_sq"][2].abs().sum() == 0
    assert torch.equal(g.buffers["tag"], torch.tensor([5.0, 2.0, 0.0, 0.0]))
    assert all(group["params"][0] is g.params[group["name"]] for group in opt.param_groups)
    # The optimiser keeps working on the new parameters.
    torch.stack([p.sum() for p in g.params.values()]).sum().backward()
    opt.step()
    assert not torch.equal(g.params["means"], means[index])


def test_prune_and_assign_reach_the_optimiser() -> None:
    g = _gaussians()
    opt = g.optimizer()
    torch.stack([p.sum() for p in g.params.values()]).sum().backward()
    opt.step()
    assert g.prune(torch.tensor([True, False, False, True, False, False])) == 2
    assert len(g) == 4
    assert len(opt.state[g.params["means"]]["exp_avg"]) == 4
    g.assign("opacities", torch.full((2,), -3.0), rows=torch.tensor([0, 3]))
    assert torch.equal(g.params["opacities"][[0, 3]], torch.full((2,), -3.0))
    state = opt.state[g.params["opacities"]]
    assert state["exp_avg"][[0, 3]].abs().sum() == 0
    assert state["exp_avg"][[1, 2]].abs().sum() > 0


def test_rows_are_an_index_or_a_mask_everywhere() -> None:
    mask = torch.tensor([False, True, False, False, True, False])
    index = torch.nonzero(mask).squeeze(-1)
    by_index, by_mask, means = _gaussians(), _gaussians(), _gaussians().get("means")
    for g, rows in ((by_index, index), (by_mask, mask)):
        g.set("opacities", 0.5, rows=rows)
        assert torch.equal(torch.nonzero(g.get("opacities") > 0.4).squeeze(-1), index)
        assert g.prune(rows) == 2
        assert torch.equal(g.get("means"), means[~mask])
    assert by_index.prune([3, 3]) == 1  # ty: ignore[invalid-argument-type] - a list will do
    g = _gaussians()
    for wrong in (mask.float(), mask[:, None], mask[:3], index[None], mask.byte()):
        for change in (g.prune, g.remap, lambda rows: g.set("means", 0.0, rows=rows), lambda r: strategies.halve(g, r)):
            with pytest.raises(ValueError, match=r"an index \[M\] of integers or a mask \[6\] of bools, not torch"):
                change(wrong)
    for change, everything in ((g.prune, ~torch.zeros_like(mask)), (g.remap, torch.zeros_like(mask))):
        with pytest.raises(EmptyError, match="no Gaussian would be left"):
            change(everything)
    assert torch.equal(g.get("means"), means)
    g.remap(mask)
    assert torch.equal(g.get("means"), means[mask])


def test_get_and_set_have_rendered_units() -> None:
    g = _gaussians()
    opt = g.optimizer()
    torch.stack([p.sum() for p in g.params.values()]).sum().backward()
    opt.step()
    before = g.get("scales").detach().clone()
    g.set("opacities", 0.01, rows=g.get("opacities") > 0.05)  # the opacity reset of 3DGS in a line
    assert torch.allclose(g.get("opacities"), torch.full((6,), 0.01))
    assert not opt.state[g.params["opacities"]]["exp_avg"].any()  # or it would go on rising as before
    g.set("scales", before[:2] * 2, rows=torch.tensor([4, 5]))
    assert torch.allclose(g.get("scales")[4:], before[:2] * 2)
    assert torch.equal(g.get("scales")[:4], before[:4])
    g.set("means", g.get("means") + 1)
    g.set("opacities", 1.0)
    assert bool(torch.isfinite(g.params["opacities"]).all())
    with pytest.raises(KeyError, match=r"no attribute 'opacity'; there are means, scales"):
        g.get("opacity")


def test_an_attribute_of_your_own_follows_the_set() -> None:
    g = _gaussians()
    opt = g.optimizer()
    feature = torch.arange(12.0).reshape(6, 2)
    g.add("feature", feature, lr=0.1)
    (g.get("feature").sum() + g.get("means").sum()).backward()
    opt.step()
    assert torch.allclose(g.get("feature"), feature - 0.1)
    g.prune(torch.arange(6) < 4)
    assert torch.allclose(g.get("feature"), feature[4:] - 0.1)
    assert len(opt.state[g.params["feature"]]["exp_avg"]) == 2
    other = g.copy()
    other.set("feature", 0.0)
    assert bool(g.get("feature").all())
    assert not other.optimizers
    for name, rows in (("feature", 2), ("new", 3)):
        with pytest.raises(ValueError, match="2 rows"):
            g.add(name, torch.zeros(rows, 1), lr=0.1)


def test_a_set_with_an_attribute_of_your_own_goes_into_a_file(tmp_path: Path) -> None:
    """Also the set of a run that is still going, which holds callbacks and optimisers."""
    g = _gaussians()
    g.add("feature", torch.arange(12.0).reshape(6, 2), lr=0.1)
    g.optimizer()
    g.on_change.append(lambda _name: None)
    torch.save(g, tmp_path / "set.pt")
    back = torch.load(tmp_path / "set.pt", weights_only=False)
    assert all(torch.equal(back.params[name], g.params[name]) for name in g.params)
    assert (back.schema, back.optimizers, back.on_change) == (g.schema, [], [])
    assert repr(back) == "<6 Gaussians on cpu: means, scales, quats, opacities, sh0, shN, feature>"
    with pytest.raises(ValueError, match=r"\['feature'\] are not in the schema: `add` them after"):
        Gaussians(g.params)  # they would be missing without a word


def test_postponed_updates_are_applied_before_colours_are_read() -> None:
    g = _gaussians()
    calls: list[int] = []
    g.params.settle = lambda: calls.append(1)
    assert "sh0" in g.params
    assert next(iter(g.params)) == "means"
    g.get("opacities")
    assert not calls
    g.get("sh0")
    dict(g.params)
    assert len(calls) == 3


def test_along_the_curve_neighbours_follow_each_other() -> None:
    def step(points: torch.Tensor) -> float:
        return float((points[1:] - points[:-1]).norm(dim=-1).median())

    points = torch.rand(4096, 3, generator=torch.Generator().manual_seed(0))
    order = curve_order(points)
    assert order.sort().values.tolist() == list(range(4096))
    assert step(points) > 0.6
    assert step(points[order]) < 0.08  # the mean distance to the nearest neighbour is 0.035
    points[7] = 1e6  # one far point: the cells stay as fine as they were
    assert step(points[curve_order(points)]) < 0.08
    assert curve_order(torch.zeros(5, 3)).tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("strategy", ["budget", "classic", "mcmc"])
def test_refining_leaves_neighbours_next_to_each_other(strategy: str) -> None:
    scene, _ = synthetic_scene(n_gaussians=200, n_views=4, size=16)
    size = [] if strategy == "classic" else [400]
    rule = getattr(strategies, strategy)(*size, start=0, every=2)
    run = Run(scene, strategy=rule, steps=12, sh_degree=1)
    run.train(until=4)  # ends with a round
    means = run.gaussians.params["means"]
    assert len(means) > 200
    assert curve_order(means).tolist() == list(range(len(means)))

"""A stand-in for the GPU: every launch is checked against the kernel's C prototype, outputs are faked."""

from __future__ import annotations

import torch

from camelsplat import _kernels
from camelsplat.ops import cuda

DTYPES = {
    "float*": (torch.float32,),
    "int*": (torch.int32,),
    "long long*": (torch.int64,),
    "short*": (torch.int16,),
    "unsigned char*": (torch.bool, torch.uint8),
    "unsigned short*": (torch.bfloat16,),
    "void*": (torch.float32, torch.bfloat16),  # as the `_bf16` argument beside it says
}
TILES_PER_GAUSSIAN = 2


class FakeKernels:
    """Replaces `cuda.launch`. Records the kernel names and writes plausible values to the outputs."""

    def __init__(self) -> None:
        self.launched: list[str] = []

    def __call__(
        self,
        name: str,
        device: torch.device,
        grid: int | tuple[int, int],
        threads: int | tuple[int, int],
        args: tuple,
        smem: int = 0,
    ) -> None:
        proto = cuda.prototypes()[name]
        _kernels.pack_args(cuda.signature(name), args)  # count and packability
        grids = grid if isinstance(grid, tuple) else (grid,)
        block = threads if isinstance(threads, tuple) else (threads,)
        assert len(grids) == len(block), name
        assert all(type(g) is int and g >= 1 for g in grids), name
        assert 1 <= torch.tensor(block).prod() <= 1024, name
        assert 0 <= smem <= 48 * 1024, name  # what every device gives a block without opting in
        for (ctype, param), arg in zip(proto, args, strict=True):
            where = f"{name}({param})"
            if ctype.endswith("*"):
                assert arg is None or isinstance(arg, torch.Tensor), where
                if arg is not None:
                    assert arg.device == device, where
                    assert arg.dtype in DTYPES[ctype], where
            elif ctype == "float":
                assert isinstance(arg, (int, float)), where
            else:
                assert type(arg) is int, where
        by_name = {param: arg for (_, param), arg in zip(proto, args, strict=True)}
        for param in (k for k in by_name if k.endswith("_bf16")):
            moments = [by_name[param.replace("_bf16", end)].dtype for end in ("_m", "_v")]
            assert moments == [torch.bfloat16 if by_name[param] else torch.float32] * 2, f"{name}({param})"
        self._fake_outputs(name, by_name)
        self.launched.append(name)

    def _fake_outputs(self, name: str, a: dict) -> None:  # noqa: C901, PLR0912
        if name in ("cs_projection_fwd", "cs_projection_act_fwd"):
            a["radii"].fill_(4)
            a["means2d"].fill_(8.0)
            a["depths"].fill_(1.0)
            a["conics"].fill_(1.0)
            if name == "cs_projection_act_fwd":
                a["opac_out"].copy_(torch.sigmoid(a["logits"]))
                a["tiles_per_gauss"].fill_(TILES_PER_GAUSSIAN)
        elif name == "cs_intersect_count":
            a["tiles_per_gauss"].fill_(TILES_PER_GAUSSIAN)
        elif name in ("cs_intersect_emit_tiles_i16", "cs_intersect_emit_tiles_i32"):
            _fake_emit_tiles(a)
        elif name.startswith("cs_raster_fwd_c"):
            values, image = ("colors", "render_colors") if "_c3_" in name else ("channels", "render")
            assert a[image].shape[2] == a[values].shape[1] == int(name[15])
            a[image].fill_(0.25)
            a["render_alphas"].fill_(0.5)
            a["last_ids"].zero_()
        elif name.startswith("cs_sh_colors_lazy_fwd"):
            assert a["K"] == a["shN"].shape[1]
            assert a["step"] < a["c0_step_size"].shape[0]
            a["colors"].fill_(0.5)
        elif name == "cs_ssim_l1_fwd":
            assert a["sums"].shape == (2,)
            a["sums"].fill_(float(a["H"] * a["W"] * a["CH"]) * 0.5)
        elif name == "cs_ssim_l1_bwd":
            a["dL_dimg1"].fill_(1e-3)
        elif name.startswith("cs_raster_bwd_c"):
            channels = int(name[15])
            assert a["v_render"].shape[2] == a["channels"].shape[1] == channels
            assert a["out"].shape[1] == channels + (8 if "_abs1" in name else 6)
            if name.endswith("_det"):
                assert a["det_scale"] == cuda.DET_SCALE
                a["out"].fill_(1 << 40)  # 2^-10 after the conversion
        elif name.startswith("cs_sh_colors_lazy_bwd_adam"):
            assert a["vcs"] == a["v_colors"].shape[1]
            a["sh0"].sub_(0.01)  # a visible change, so that tests see the step
            a["last"].fill_(a["step"])
        elif name.startswith("cs_sh_l1plus_bwd_d"):
            a["v_coeffs"].fill_(1e-3)  # every row, visible or not, as the kernel does
        elif name == "cs_projection_geometry_adam":
            a["means_p"].sub_(0.01)
            if a["stat_grad2d"] is not None:
                a["stat_grad2d"].add_(1.0)
                a["stat_count"].add_(1.0)
        elif name.startswith("cs_sh_lazy_catchup_"):
            assert a["n_elems"] == a["p"].numel()
            assert a["KD"] == a["p"][0].numel()


def _fake_emit_tiles(a: dict) -> None:
    """`cs_intersect_emit_tiles_*`: every Gaussian in `order` writes its own TILES_PER_GAUSSIAN slots from `starts`."""
    assert a["order"].shape == a["starts"].shape == (a["count"],)
    assert a["tile_ids"].shape[0] == TILES_PER_GAUSSIAN * a["count"]
    assert bool((a["starts"] % TILES_PER_GAUSSIAN == 0).all()), "each Gaussian's own slots"
    order = a["order"].tolist()
    assert len(set(order)) == len(order), "distinct Gaussians"
    assert all(0 <= g < a["means2d"].shape[0] for g in order)
    slots = (a["starts"][:, None] + torch.arange(TILES_PER_GAUSSIAN)).flatten()
    a["tile_ids"][slots] = torch.arange(TILES_PER_GAUSSIAN, dtype=a["tile_ids"].dtype).repeat(a["count"])
    a["flatten_ids"][slots] = a["order"].to(torch.int32).repeat_interleave(TILES_PER_GAUSSIAN)

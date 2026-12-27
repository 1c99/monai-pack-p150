"""The host plan of SwinUNETR (swin_plan.run_torch) against MONAI's own forward, in float32 and float64.

Random weights at roi 64^3 cover every index table kind (padding to whole windows, shifted windows, the window that
shrinks to the grid at the last stage); the bundle's weights at 96^3 cover the real network when its files are present.
"""
import pytest
import torch

monai = pytest.importorskip("monai")
from monai.networks.nets import SwinUNETR  # noqa: E402

from tt_monai_pack import swin_plan  # noqa: E402
from tt_monai_pack.bundle import SWIN, bundle_dir, load_network  # noqa: E402


def _random_net(seed=0, feature_size=48):
    torch.manual_seed(seed)
    net = SwinUNETR(in_channels=1, out_channels=14, feature_size=feature_size, use_checkpoint=False, spatial_dims=3)
    with torch.no_grad():
        for m in net.modules():
            if hasattr(m, "relative_position_bias_table"):
                m.relative_position_bias_table.normal_(0, 0.5)
    return net.eval()


def _check(net, roi, dtype, tol, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((1, 1) + roi, generator=g, dtype=torch.float64).to(dtype)
    net = net.to(dtype)
    plan = swin_plan.plan_swin_unetr(net, roi)
    ref = swin_plan.monai_stages(net, x)
    with torch.inference_mode():
        if dtype == torch.float64:
            plan = _plan_to(plan, dtype)
        got, stages = swin_plan.run_torch(plan, x, keep=True)
    for name, t in stages.items():
        err = (t.double() - ref[name].double()).abs().max().item()
        scale = ref[name].double().abs().max().item()
        assert err <= tol * max(scale, 1.0), (name, err, scale)
    err = (got.double() - ref["logits"].double()).abs().max().item()
    assert err <= tol * max(ref["logits"].abs().max().item(), 1.0), err
    return plan


def _plan_to(plan, dtype):
    """Every float tensor of the plan in dtype (for the float64 check)."""
    import dataclasses

    def conv(o):
        if isinstance(o, torch.Tensor):
            return o.to(dtype) if o.is_floating_point() else o
        if dataclasses.is_dataclass(o):
            return type(o)(**{f.name: conv(getattr(o, f.name)) for f in dataclasses.fields(o)})
        if isinstance(o, list):
            return [conv(v) for v in o]
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        return o
    return conv(plan)


def test_index_tables_are_permutations():
    net = _random_net()
    plan = swin_plan.plan_swin_unetr(net, (64, 64, 64))
    for st in plan.stages:
        n = st.dims[0] * st.dims[1] * st.dims[2]
        for blk in st.blocks:
            real = blk.part[blk.part < n]
            assert torch.equal(real.sort().values, torch.arange(n))           # every grid row in exactly one slot
            assert torch.equal(blk.part[blk.rev], torch.arange(n))            # reverse . partition = identity
        assert torch.equal(st.merge.sort().values, torch.arange(n))           # PatchMerging's 8 slices tile the grid
    assert plan.stages[-1].window == (4, 4, 4) and not plan.stages[-1].blocks[1].shifted


def test_plan_equals_monai_float64_random():
    _check(_random_net(), (64, 64, 64), torch.float64, 1e-9)


def test_plan_equals_monai_float32_random():
    _check(_random_net(), (64, 64, 64), torch.float32, 2e-4)


@pytest.mark.skipif(not (bundle_dir(SWIN) / "models" / "model.pt").is_file(), reason="bundle not fetched")
def test_plan_equals_monai_bundle_96():
    net = load_network(SWIN)
    plan = _check(net, (96, 96, 96), torch.float32, 2e-4)
    assert [st.window for st in plan.stages] == [(7, 7, 7)] * 3 + [(6, 6, 6)]
    assert [st.n_win for st in plan.stages] == [343, 64, 8, 1]

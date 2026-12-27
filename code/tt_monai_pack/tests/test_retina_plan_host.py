"""The RetinaNet host plan equals MONAI's forward (float64 exact up to summation order, float32 close)."""
import pytest
import torch
import torch.nn.functional as F

from tt_monai_pack import retina_plan as rp


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def test_fold_input_equals_conv_padding():
    x = torch.randn(1, 1, 5, 6, 9, dtype=torch.float64)
    w = torch.randn(4, 1, 7, 7, 7, dtype=torch.float64)
    ref = F.conv3d(x, w, None, (2, 2, 1), (3, 3, 3))
    wf = w[:, 0].permute(0, 3, 1, 2)
    got = F.conv3d(rp.fold_input(x, 3), wf.unsqueeze(-1), None, (2, 2, 1), (3, 3, 0))
    assert torch.allclose(got, ref, atol=1e-12)


@pytest.mark.parametrize("shape", [(8, 8, 8), (7, 10, 5), (64, 64, 64)])
def test_separable_maxpool(shape):
    x = torch.relu(torch.randn(1, 3, *shape, dtype=torch.float64))
    ref = F.max_pool3d(x, 3, 2, 1)
    got = rp.maxpool_k3s2p1(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
    assert torch.equal(got, ref)


def test_upsample_and_subsample():
    x = torch.randn(1, 4, 3, 5, 2, dtype=torch.float64)
    up = F.interpolate(x, size=(6, 10, 4), mode="nearest")
    assert torch.equal(rp.upsample2(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3), up)
    y = torch.randn(1, 4, 6, 6, 6, dtype=torch.float64)
    assert torch.equal(rp.subsample2(y.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3), F.max_pool3d(y, 1, 2))


def test_group_norm():
    gn = torch.nn.GroupNorm(8, 256).double()
    with torch.no_grad():
        gn.weight.uniform_(0.5, 1.5)
        gn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, 256, 4, 4, 4, dtype=torch.float64) * 3 + 1
    ref = torch.relu(gn(x))
    got = rp.group_norm_relu(x.permute(0, 2, 3, 4, 1), rp.GN(8, gn.weight.detach(), gn.bias.detach(), gn.eps))
    assert torch.allclose(got.permute(0, 4, 1, 2, 3), ref, atol=1e-12)


@pytest.fixture(scope="module")
def net():
    from tt_monai_pack import bundle
    try:
        return bundle.load_network(bundle.LUNG)
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"bundle not on this machine: {e}")


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-9), (torch.float32, 2e-4)])
def test_plan_equals_monai(net, dtype, tol):
    torch.manual_seed(0)
    x = torch.rand(1, 1, 64, 64, 32, dtype=dtype) * 2 - 1
    n = net.to(dtype)
    plan = rp.plan_retinanet(n)
    ref = rp.monai_stages(n, x)
    got = rp.run_torch(plan, x)
    assert set(got) == set(ref)
    for k in ref:
        assert got[k].shape == ref[k].shape, k
        assert _rel(got[k], ref[k]) < tol, (k, _rel(got[k], ref[k]))
    outs = rp.network_outputs(n, x)
    lv = rp.levels(got)
    for key in ("cls", "box"):
        assert [tuple(t.shape[2:]) for t in outs[key]] == rp.output_shapes((64, 64, 32))
        for a, b in zip(lv[key], outs[key]):
            assert _rel(a, b) < tol
    n.float()

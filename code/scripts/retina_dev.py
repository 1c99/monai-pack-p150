"""M2 development run of TtRetinaNet on the development crop or a random input (never a gate input).

    dev/locked.sh 12000 1800 card python -P code/scripts/retina_dev.py --input dev [--profile accurate]

Prints a stage table (device vs MONAI fp32 on the CPU, same process) and timings; --out writes it as JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_monai_pack import bundle, gate, retina_plan  # noqa: E402
from tt_monai_pack._vendor.tt_med_common import metrics  # noqa: E402


def load_input(spec: str) -> torch.Tensor:
    if spec.startswith("random:"):
        g = torch.Generator().manual_seed(int(spec.split(":")[1]))
        return torch.rand((1, 1) + gate.LUNG_CROP, generator=g) * 2 - 1
    assert spec == "dev", "development runs read the development crop or random inputs only"
    index = json.loads((bundle.REPO / "eval/cache/inputs/index.json").read_text())["lung"]
    (case,) = gate.LUNG_CASES["dev"]
    rec = index[case]
    assert rec["split"] == "dev"
    (t,) = rec["tiles"].values()
    return torch.load(bundle.REPO / t["file"], weights_only=False)["x"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="dev")
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    import ttnn
    from tt_monai_pack._vendor.tt_med_common.device import open_p150
    from tt_monai_pack.tt.retina import TtRetinaNet
    x = load_input(a.input)
    net = bundle.load_network(bundle.LUNG)
    t = time.perf_counter()
    ref = retina_plan.monai_stages(net, x)
    cpu_s = time.perf_counter() - t
    plan = retina_plan.plan_retinanet(net)
    rep = {"input": a.input, "profile": a.profile, "cpu_fp32_s_torch_defaults": cpu_s, "stages": {}}
    with open_p150() as dev:
        t = time.perf_counter()
        tt = TtRetinaNet(plan, dev, a.profile)
        rep["build_s"] = time.perf_counter() - t
        xd = tt.upload(x)
        res = tt.forward_device(xd, keep=True)
        rep["stage_seconds_first"] = dict(tt.stage_seconds)
        from tt_monai_pack.tt import retina as tr
        from tt_monai_pack._vendor.tt_med_common.unet import tile_io
        alt = {"pool2d": tr.maxpool_pool2d(res["stem"]), "strided": tr.maxpool_strided(res["stem"])}
        alt = {k: tile_io.download(v, v.shape[-1]) for k, v in alt.items()}
        got = tt.download(res)
        host_pool = retina_plan.maxpool_k3s2p1(got["stem"].permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        rep["pool_exact"] = {"used": bool(torch.equal(host_pool, got["pool"])),
                             **{k: bool(torch.equal(host_pool, v)) for k, v in alt.items()}}
        print("device max pool == host max pool of the device stem:", rep["pool_exact"], flush=True)
        for name in ref:
            m = metrics.stage_metrics(ref[name].float(), got[name])
            rep["stages"][name] = m
            print(f"{name:7s} pcc {m['pcc']:.6f} nrmse {m['nrmse']:.5f} max_abs {m['max_abs']:.4g} "
                  f"(|ref| {m['golden_absmax']:.3g})", flush=True)
        cls_ref = torch.cat([ref[f"cls{i}"].flatten() for i in range(3)])
        cls_dev = torch.cat([got[f"cls{i}"].flatten() for i in range(3)])
        k = 100
        top = torch.topk(torch.sigmoid(cls_ref.double()), k).indices
        rep["top100_prob_abs_err_max"] = float((torch.sigmoid(cls_dev.double())[top]
                                                - torch.sigmoid(cls_ref.double())[top]).abs().max())
        times = []
        for _ in range(a.repeat):
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            r = tt.forward_device(xd)
            ttnn.synchronize_device(dev)
            times.append(time.perf_counter() - t)
            for v in r.values():
                ttnn.deallocate(v)
        ttnn.deallocate(xd)
        rep["device_forward_s"] = times
        xd2 = tt.upload(x)
        r = tt.forward_device(xd2, keep=True)                  # warm, synchronized after every stage
        rep["stage_seconds_warm"] = dict(tt.stage_seconds)
        for v in r.values():
            ttnn.deallocate(v)
        ttnn.deallocate(xd2)
        t = time.perf_counter()
        _ = tt(x)
        rep["host_to_host_s"] = time.perf_counter() - t
    print(json.dumps({k: v for k, v in rep.items() if k != "stages"}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()

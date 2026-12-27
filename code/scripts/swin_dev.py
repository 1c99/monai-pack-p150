"""M2 development run of TtSwinUNETR on a development tile or a random input (never a gate input).

    dev/locked.sh 20000 1800 card python -P code/scripts/swin_dev.py --input dev:msd_spleen_2_A [--profile accurate]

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
from tt_monai_pack import bundle, gate, swin_plan  # noqa: E402
from tt_monai_pack._vendor.tt_med_common import metrics  # noqa: E402


def load_input(spec: str) -> torch.Tensor:
    kind, name = spec.split(":", 1)
    if kind == "random":
        return torch.rand((1, 1) + gate.SWIN_ROI, generator=torch.Generator().manual_seed(int(name)))
    if kind != "dev":
        sys.exit("development runs read development or random inputs only")
    index = json.loads((bundle.REPO / "eval/cache/inputs/index.json").read_text())["swin"]
    case = "msd:" + name.rsplit("_", 1)[0] if name.startswith("msd_") else None
    for c, rec in index.items():
        for tile, t in rec["tiles"].items():
            if f"{c.replace(':', '_')}_{tile}" == name:
                if rec["split"] != "dev":
                    sys.exit(f"{c} is a {rec['split']} case")
                return torch.load(bundle.REPO / t["file"], weights_only=False)["x"]
    sys.exit(f"no development tile {name} ({case})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="dev:msd_spleen_2_A")
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    import ttnn
    from tt_monai_pack._vendor.tt_med_common.device import open_p150
    from tt_monai_pack.tt.swin import TtSwinUNETR
    x = load_input(a.input)
    net = bundle.load_network(bundle.SWIN)
    t = time.perf_counter()
    ref = swin_plan.monai_stages(net, x)
    cpu_s = time.perf_counter() - t
    plan = swin_plan.plan_swin_unetr(net, gate.SWIN_ROI)
    rep = {"input": a.input, "profile": a.profile, "cpu_fp32_s_torch_defaults": cpu_s, "stages": {}}
    with open_p150() as dev:
        t = time.perf_counter()
        tt = TtSwinUNETR(plan, dev, a.profile)
        rep["build_s"] = time.perf_counter() - t
        xd = tt.upload(x)
        res = tt.forward_device(xd, keep=True)
        rep["stage_seconds_first"] = dict(tt.stage_seconds)
        logits = __import__("tt_monai_pack._vendor.tt_med_common.unet.tile_io", fromlist=["x"]).download(
            res["logits"], tt.num_classes)
        ttnn.deallocate(res["logits"])
        stages = tt.read_stages(res)
        stages["logits"] = logits
        for name, v in stages.items():
            m = metrics.stage_metrics(ref[name].float(), v)
            rep["stages"][name] = m
            print(f"{name:10s} pcc {m['pcc']:.6f} nrmse {m['nrmse']:.5f} max_abs {m['max_abs']:.4g} "
                  f"(|ref| {m['golden_absmax']:.3g})", flush=True)
        rep["label_agreement"] = float((ref["logits"].argmax(1) == logits.argmax(1)).double().mean())
        times = []
        for _ in range(a.repeat):
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            r = tt.forward_device(xd)
            ttnn.synchronize_device(dev)
            times.append(time.perf_counter() - t)
            ttnn.deallocate(r["logits"])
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

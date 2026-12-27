"""Speed, reported and never gated (docs/GATES.md section 8.5). Device and CPU fp32 in one process, alternating, after a
warm-up; the load average is recorded with every timing. The CPU label comes from the environment: run once plain
(the torch defaults of the PC) and once after `source dev/canonical.sh`.

    dev/locked.sh 16000 3600 card python -P code/scripts/bench.py --what swin_tile --out <json>
    --what swin_tile | lung_crop | lung_window   (swin_volume: code/scripts/volumes.py)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_monai_pack import bundle, cases, gate  # noqa: E402
from tt_monai_pack._vendor.tt_med_common import refmanifest  # noqa: E402
import make_refs  # noqa: E402

LUNG_WINDOW = (512, 512, 192)


def _load():
    return os.getloadavg()[0]


def lung_window_input(case: str) -> torch.Tensor:
    """The bundle's infer_patch_size window from a case's preprocessed volume, centred, zero-padded where the volume
    is shorter."""
    pre = bundle.preprocessing_for(bundle.LUNG)
    vol = pre({"image": str(cases.ct_path(case))})["image"].as_tensor().float()
    size = [max(s, r) for s, r in zip(vol.shape[1:], LUNG_WINDOW)]
    start = [(s - r) // 2 for s, r in zip(size, LUNG_WINDOW)]
    return gate.cut(vol, start, LUNG_WINDOW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=("swin_tile", "lung_crop", "lung_window"), required=True)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--cpu-repeat", type=int)
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--window-case", default=gate.LUNG_CASES["gate"][0])
    ap.add_argument("--out")
    a = ap.parse_args()
    import ttnn
    from tt_monai_pack._vendor.tt_med_common.device import open_p150
    g = "swin" if a.what.startswith("swin") else "lung"
    net = bundle.load_network(make_refs.NAMES[g])
    if a.what == "lung_window":
        sample, x = f"{a.window_case}:window", lung_window_input(a.window_case)
    else:
        sample, x = make_refs.inputs(g, "gate")[0]
    host = refmanifest.host_env()
    rep = {"what": a.what, "sample": sample, "shape": list(x.shape), "host": host,
           "cpu_label": "canonical" if not host["deviations"] else "torch defaults (" + ", ".join(host["deviations"]) + ")",
           "device_forward_s": [], "host_to_host_s": [], "cpu_fp32_s": [], "loadavg": []}
    with open_p150() as dev:
        if g == "swin":
            from tt_monai_pack import swin_plan
            from tt_monai_pack.tt import swin as tt_mod
            tt = tt_mod.TtSwinUNETR(swin_plan.plan_swin_unetr(net, gate.SWIN_ROI), dev)
        else:
            from tt_monai_pack import retina_plan
            from tt_monai_pack.tt import retina as tt_mod
            tt = tt_mod.TtRetinaNet(retina_plan.plan_retinanet(net), dev)
        rep["profile"] = tt.prof.name

        def device_forward():
            xd = tt.upload(x)
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            r = tt.forward_device(xd)
            ttnn.synchronize_device(dev)
            s = time.perf_counter() - t
            for v in r.values():
                ttnn.deallocate(v)
            ttnn.deallocate(xd)
            return s

        def host_to_host():
            t = time.perf_counter()
            _ = tt(x)
            return time.perf_counter() - t

        def cpu():
            t = time.perf_counter()
            with torch.inference_mode():
                _ = net(x)
            return time.perf_counter() - t

        t = time.perf_counter()
        device_forward()
        host_to_host()
        rep["warmup_device_s"] = time.perf_counter() - t
        cpu_n = a.repeat if a.cpu_repeat is None else a.cpu_repeat
        if not a.no_cpu and cpu_n:
            rep["warmup_cpu_s"] = cpu()
        for i in range(a.repeat):
            rep["loadavg"].append(_load())
            rep["device_forward_s"].append(device_forward())
            rep["host_to_host_s"].append(host_to_host())
            if not a.no_cpu and i < cpu_n:
                rep["cpu_fp32_s"].append(cpu())
            print(f"{a.what} {i}: device {rep['device_forward_s'][-1] * 1e3:.1f} ms, host-to-host "
                  f"{rep['host_to_host_s'][-1] * 1e3:.1f} ms, cpu "
                  f"{rep['cpu_fp32_s'][-1] if rep['cpu_fp32_s'] and i < cpu_n else float('nan'):.2f} s, "
                  f"load {rep['loadavg'][-1]:.1f}", flush=True)

    def med(v):
        return sorted(v)[len(v) // 2] if v else None
    rep["median"] = {k: med(rep[k]) for k in ("device_forward_s", "host_to_host_s", "cpu_fp32_s")}
    print(json.dumps({k: rep[k] for k in ("what", "cpu_label", "median")}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()

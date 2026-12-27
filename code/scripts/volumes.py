"""Swin UNETR whole volumes, reported and not gated (docs/GATES.md sections 8.1, 8.2 and the volume timing of 8.5).

The bundle's inferer (SlidingWindowInferer, roi 96^3, sw_batch_size 4, overlap 0.5, constant blend, fp32 blending in
MONAI) over each gate case's preprocessed volume, fp32 CPU and device. Device-vs-fp32 figures without a v2 bound.
For the TotalSegmentator case, the bundle's postprocessing (softmax, Invertd, argmax) and the Dice per BTCV organ
against the case's TotalSegmentator masks.

    dev/locked.sh 20000 7200 card python -P code/scripts/volumes.py --out <json>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_monai_pack import bundle, cases, gate, swin_plan  # noqa: E402
from tt_monai_pack._vendor.tt_med_common import metrics, refmanifest  # noqa: E402

BTCV_TO_TOTALSEG = {1: "spleen", 2: "kidney_right", 3: "kidney_left", 4: "gallbladder", 5: "esophagus", 6: "liver",
                    7: "stomach", 8: "aorta", 9: "inferior_vena_cava", 10: "portal_vein_and_splenic_vein",
                    11: "pancreas", 12: "adrenal_gland_right", 13: "adrenal_gland_left"}


def organ_dice(a: torch.Tensor, b: torch.Tensor) -> dict:
    out = {}
    for k in gate.SWIN_ORGANS:
        d = metrics.dice((a == k).numpy(), (b == k).numpy(), empty=None)
        out[str(k)] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=gate.SWIN_CASES["gate"])
    ap.add_argument("--out")
    a = ap.parse_args()
    import ttnn
    from monai.inferers import SlidingWindowInferer
    from monai.transforms import Activationsd, AsDiscreted, Invertd
    from tt_monai_pack._vendor.tt_med_common.device import open_p150
    from tt_monai_pack.tt.swin import TtSwinUNETR
    net = bundle.load_network(bundle.SWIN)
    pre = bundle.preprocessing_for(bundle.SWIN)
    inferer = SlidingWindowInferer(roi_size=gate.SWIN_ROI, sw_batch_size=4, overlap=0.5, mode="constant")
    host = refmanifest.host_env()
    rep = {"cpu_label": "canonical" if not host["deviations"] else "torch defaults", "host": host, "cases": {}}
    with open_p150() as dev:
        tt = TtSwinUNETR(swin_plan.plan_swin_unetr(net, gate.SWIN_ROI), dev)
        rep["profile"] = tt.prof.name
        calls = [0]

        def device_predictor(batch: torch.Tensor) -> torch.Tensor:
            outs = []
            for i in range(batch.shape[0]):
                calls[0] += 1
                outs.append(tt(batch[i:i + 1].float()))
            return torch.cat(outs)

        _ = tt(torch.zeros((1, 1) + gate.SWIN_ROI))          # warm-up (program compile)
        ttnn.synchronize_device(dev)
        for case in a.cases:
            d = pre({"image": str(cases.ct_path(case))})
            img = d["image"]
            x = img.unsqueeze(0)
            r = {"volume_shape": list(img.shape), "loadavg_before": os.getloadavg()[0]}
            calls[0] = 0
            t = time.perf_counter()
            with torch.inference_mode():
                pred_dev = inferer(x, device_predictor)
            r["device_volume_s"] = time.perf_counter() - t
            r["windows"] = calls[0]
            t = time.perf_counter()
            with torch.inference_mode():
                pred_cpu = inferer(x, net)
            r["cpu_fp32_volume_s"] = time.perf_counter() - t
            r["loadavg_after"] = os.getloadavg()[0]
            la, lb = pred_cpu.argmax(1)[0], pred_dev.argmax(1)[0]
            r["label_agreement_vs_fp32"] = float((la == lb).double().mean())
            r["organ_dice_vs_fp32"] = organ_dice(la, lb)
            vals = [v for v in r["organ_dice_vs_fp32"].values() if v is not None]
            r["organ_dice_vs_fp32_mean"] = sum(vals) / len(vals)
            r["logits_nrmse_vs_fp32"] = metrics.nrmse(pred_cpu.double().flatten(), pred_dev.double().flatten())
            print(case, json.dumps({k: v for k, v in r.items() if k != "organ_dice_vs_fp32"}), flush=True)
            if case.startswith("totalseg:"):
                import nibabel as nib
                post = [Activationsd(keys="pred", softmax=True),
                        Invertd(keys="pred", transform=pre, orig_keys="image", nearest_interp=False, to_tensor=True),
                        AsDiscreted(keys="pred", argmax=True)]
                labels = {}
                for name, pred in (("fp32", pred_cpu), ("device", pred_dev)):
                    dd = {"image": img, "pred": pred[0]}
                    for tr in post:
                        dd = tr(dd)
                    labels[name] = dd["pred"][0].as_tensor().to(torch.int16) if hasattr(dd["pred"], "as_tensor") \
                        else torch.as_tensor(dd["pred"][0]).to(torch.int16)
                dice = {}
                for k, organ in BTCV_TO_TOTALSEG.items():
                    m = np.asarray(nib.load(str(cases.mask_path(case, organ))).dataobj) > 0
                    assert m.shape == tuple(labels["fp32"].shape), (m.shape, labels["fp32"].shape)
                    dice[organ] = {n: metrics.dice(lab.numpy() == k, m, empty=None) for n, lab in labels.items()}
                r["dice_vs_totalseg_masks"] = dice
                for n in ("fp32", "device"):
                    v = [d[n] for d in dice.values() if d[n] is not None]
                    r[f"dice_vs_totalseg_mean_{n}"] = sum(v) / len(v)
                print(case, "dice vs TotalSegmentator masks", {n: r[f"dice_vs_totalseg_mean_{n}"]
                                                                for n in ("fp32", "device")}, flush=True)
            rep["cases"][case] = r
            del pred_dev, pred_cpu
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()

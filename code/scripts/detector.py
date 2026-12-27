"""Detector outputs on the lung gate crops, reported and not gated (docs/GATES.md section 8.3).

The bundle's RetinaNetDetector (its config: anchors, score 0.02, top 1000 per level, NMS 0.22, 300 per image) on the
stored head outputs of each run (fp32 CPU reference, bf16 CPU reference, M3 device run) for each gate crop: box count,
top-10 boxes and scores, and how many fp32 boxes with score >= 0.5 have a box of the run with IoU >= 0.5.
No LUNA16 data and no nodule labels: this is agreement with fp32, not FROC.

    python -P code/scripts/detector.py --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_monai_pack import bundle  # noqa: E402
import make_refs  # noqa: E402
import run_gate  # noqa: E402


class Fixed(nn.Module):
    """Stands in for the network: returns one stored set of head outputs."""

    def __init__(self, net, out):
        super().__init__()
        for k in ("spatial_dims", "num_classes", "cls_key", "box_reg_key", "num_anchors", "size_divisible"):
            setattr(self, k, getattr(net, k))
        self.out = out

    def forward(self, images):
        return {self.cls_key: list(self.out["cls"]), self.box_reg_key: list(self.out["box"])}


def detector():
    p = bundle.parser(bundle.LUNG)
    p["device"] = "$torch.device('cpu')"
    det = p.get_parsed_content("detector")
    p.get_parsed_content("detector_ops")
    return det, p.get_parsed_content("network_def")


def detect(det, net, x, out):
    det.network = Fixed(net, out)
    det.eval()
    with torch.inference_mode():
        (res,) = det(x, use_inferer=False)
    return res[det.target_box_key].float(), res[det.pred_score_key].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    from monai.data.box_utils import box_iou
    det, net = detector()
    run_rec = json.loads((run_gate.EVID / "m3" / "lung" / "device_run.json").read_text())
    bs = det.box_selector
    rep = {"settings": {"score_thresh": bs.score_thresh, "topk_candidates_per_level": bs.topk_candidates_per_level,
                        "nms_thresh": bs.nms_thresh, "detections_per_img": bs.detections_per_img}, "crops": {}}
    for sample, x in make_refs.inputs("lung", "gate"):
        stem = sample.replace(":", "_")
        outs = {"fp32": torch.load(make_refs.REFS / "lung" / "fp32" / f"{stem}.pt", weights_only=False),
                "bf16": torch.load(make_refs.REFS / "lung" / "bf16" / f"{stem}.pt", weights_only=False),
                "device": torch.load(bundle.REPO / run_rec["samples"][sample]["path"], weights_only=False)}
        boxes = {k: detect(det, net, x, v) for k, v in outs.items()}
        b32, s32 = boxes["fp32"]
        conf = b32[s32 >= 0.5]
        r = {}
        for k, (b, s) in boxes.items():
            r[k] = {"count": int(b.shape[0]), "top10": [[round(float(v), 2) for v in bb] + [round(float(ss), 4)]
                                                         for bb, ss in zip(b[:10], s[:10])]}
            if k != "fp32":
                iou = box_iou(conf, b) if len(conf) and len(b) else torch.zeros(len(conf), 0)
                r[k]["fp32_conf_boxes"] = int(len(conf))
                r[k]["matched_iou50"] = int((iou.max(1).values >= 0.5).sum()) if iou.numel() else 0
        rep["crops"][sample] = r
        print(sample, {k: (v["count"], v.get("matched_iou50"), v.get("fp32_conf_boxes")) for k, v in r.items()},
              flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    return rep


if __name__ == "__main__":
    main()

"""Output check of the monai-pack speed re-measure (2026-12-25): on the bench's own input (first gate sample), the
device and the CPU fp32 outputs have the same shapes, are finite, agree, and the device tensors are the ones the one
M3 gate run recorded (sha256 in m3/<gate>/device_run.json).

    python -P mp_check.py swin|lung <repo> <out.json>
"""
import json
import sys
from pathlib import Path

import torch


def main():
    g, repo, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    sys.path.insert(0, str(repo / "code"))
    sys.path.insert(0, str(repo / "code" / "scripts"))
    import make_refs
    from tt_monai_pack import bundle, gate
    from tt_monai_pack._vendor.tt_med_common import refmanifest
    from tt_monai_pack._vendor.tt_med_common.device import open_p150

    net = bundle.load_network(make_refs.NAMES[g])
    sample, x = make_refs.inputs(g, "gate")[0]
    with open_p150() as dev:
        if g == "swin":
            from tt_monai_pack import swin_plan
            from tt_monai_pack.tt import swin as tt_mod
            tt = tt_mod.TtSwinUNETR(swin_plan.plan_swin_unetr(net, gate.SWIN_ROI), dev)
            d = {"logits": tt(x)}
        else:
            from tt_monai_pack import retina_plan
            from tt_monai_pack.tt import retina as tt_mod
            tt = tt_mod.TtRetinaNet(retina_plan.plan_retinanet(net), dev)
            d = tt(x)
    c = make_refs.outputs(g, net, x)
    rec = json.loads((repo / "packaging/evidence/p150/wavefive-r7-9700x/m3" / g / "device_run.json").read_text())
    res = {"gate": g, "sample": sample, "outputs": {}}
    for k, v in d.items():
        a, b = make_refs.flat(v).double(), make_refs.flat(c[k]).double()
        res["outputs"][k] = {
            "finite_device": bool(torch.isfinite(a).all()), "finite_cpu": bool(torch.isfinite(b).all()),
            "same_shape": a.shape == b.shape, "elements": a.numel(),
            "nrmse_device_vs_fp32": float(((a - b).pow(2).mean().sqrt() / (b.max() - b.min())).item()),
            "max_abs_diff": float((a - b).abs().max()),
            "equal_to_m3_device_run": refmanifest.tensor_sha256(make_refs.flat(v)) == rec["samples"][sample]["tensor_sha256"][k]}
    if g == "swin":
        res["label_agreement_device_vs_fp32"] = float((d["logits"].argmax(1) == c["logits"].argmax(1)).float().mean())
    print(json.dumps(res))
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()

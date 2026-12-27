"""Limiter profile of the 2026-12-25 speed re-measure (not a reported number: the added synchronisations slow the work).

    python -P stages.py nv <weights> <dev cache dir> <out.json>
    python -P stages.py monai swin|lung <repo>/code/scripts <out.json>

nv: one 128^3 window split into upload, network on the card, and readback (ttnn.to_torch, then the transpose and copy
into the float32 logits). monai: device forward, time to hand every op to the card against time until the card is done
(issue close to total = the host's op dispatch bounds the forward; issue far below total = the card's compute does).
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import ttnn


def med(rows):
    return {k: round(statistics.median(r[k] for r in rows), 4) for k in rows[0]}


def nv(weights, cache, out):
    from tt_nvseg import reference
    from tt_nvseg._vendor.tt_med_common.device import open_p150
    from tt_nvseg.tt import program
    from tt_nvseg.tt.model import TtVista3D

    win = torch.load(Path(cache) / "spleen_3.input.pt", weights_only=False)["window"]
    win = win.as_tensor() if hasattr(win, "as_tensor") else win
    net = reference.build(weights)
    cv = reference.class_vector()
    rows = []
    with open_p150() as d:
        model = TtVista3D(net, d, "accurate")
        be, prog = model.be, model.prog
        cw = model.class_weight(cv)
        for i in range(4):
            t0 = time.perf_counter()
            xd = be.upload(win)
            ttnn.synchronize_device(d)
            t1 = time.perf_counter()
            skips = program.encoder(be, prog, xd)
            a = program.decoder(be, prog, skips, "auto")
            y = program.class_head(be, prog, a, cw)
            ttnn.synchronize_device(d)
            t2 = time.perf_counter()
            raw = ttnn.to_torch(y)
            t3 = time.perf_counter()
            t = raw[0, 0, :, :117]
            logits = torch.empty((1, 117, 128, 128, 128), dtype=torch.float32)
            logits[0].copy_(t.t().reshape(117, 128, 128, 128))
            t4 = time.perf_counter()
            for s in skips:
                be.free(s)
            be.free(a)
            be.free(y)
            be.free(xd)
            if i:
                rows.append({"upload_s": t1 - t0, "network_s": t2 - t1, "to_torch_s": t3 - t2,
                             "transpose_copy_s": t4 - t3, "total_s": t4 - t0})
    res = {"port": "nv", "median": med(rows), "output_mb": round(logits.numel() * 4 / 1e6), "rows": rows,
           "torch_threads": torch.get_num_threads()}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["median"]))


def monai(g, scripts, out):
    sys.path.insert(0, scripts)
    sys.path.insert(0, str(Path(scripts).parent))
    import make_refs
    from tt_monai_pack import bundle, gate
    from tt_monai_pack._vendor.tt_med_common.device import open_p150

    net = bundle.load_network(make_refs.NAMES[g])
    _, x = make_refs.inputs(g, "gate")[0]
    rows = []
    with open_p150() as dev:
        if g == "swin":
            from tt_monai_pack import swin_plan
            from tt_monai_pack.tt import swin as tt_mod
            tt = tt_mod.TtSwinUNETR(swin_plan.plan_swin_unetr(net, gate.SWIN_ROI), dev)
        else:
            from tt_monai_pack import retina_plan
            from tt_monai_pack.tt import retina as tt_mod
            tt = tt_mod.TtRetinaNet(retina_plan.plan_retinanet(net), dev)
        for i in range(6):
            xd = tt.upload(x)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = tt.forward_device(xd)
            t1 = time.perf_counter()
            ttnn.synchronize_device(dev)
            t2 = time.perf_counter()
            for v in r.values():
                ttnn.deallocate(v)
            ttnn.deallocate(xd)
            if i:
                rows.append({"issue_s": t1 - t0, "total_s": t2 - t0})
    res = {"port": "monai", "gate": g, "median": med(rows), "rows": rows}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["median"]))


if __name__ == "__main__":
    {"nv": nv, "monai": monai}[sys.argv[1]](*sys.argv[2:])

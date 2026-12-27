"""M3 (docs/GATES.md section 7 step 5): one device run per gate, then the v2 score.

    source dev/env.sh
    dev/locked.sh 14000 3600 card python -P code/scripts/run_gate.py device --gate swin
    python -P code/scripts/run_gate.py score --gate swin       # needs the committed reference manifest
    python -P code/scripts/run_gate.py pack                     # the pack verdict over both gates' rows

`device` refuses a dirty checkout, an input that differs from eval/cache/inputs/index.json and a second run (its
record under packaging/evidence/p150/wavefive-r7-9700x/m3/<gate>/ exists). Outputs go to the git-ignored
eval/cache/device/<gate>/, their sha256 into the record.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_monai_pack import bundle, gate  # noqa: E402
from tt_monai_pack._vendor.tt_med_common import gates_v2, refmanifest  # noqa: E402
import make_refs  # noqa: E402

REPO = bundle.REPO
EVID = REPO / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x"
DEVICE_CACHE = REPO / "eval" / "cache" / "device"
OUTPUT_OF = {"logits_pcc": "logits", "logits_nrmse": "logits", "hs4_pcc": "hs4", "hs4_nrmse": "hs4",
             "label_agreement": "logits", "organ_dice": "logits",
             "cls_logits_pcc": "cls", "cls_logits_nrmse": "cls", "box_reg_pcc": "box", "box_reg_nrmse": "box",
             "top100_prob_abs_err": "cls"}


def _finite(out: dict) -> bool:
    return all(bool(torch.isfinite(t).all()) for v in out.values() for t in (v if isinstance(v, list) else [v]))


def device(g: str) -> None:
    commit = make_refs.head()
    rec_path = EVID / "m3" / g / "device_run.json"
    started = EVID / "m3" / g / "device_run.started.json"
    for p in (rec_path, started):
        if p.exists():
            sys.exit(f"{p.relative_to(REPO)} exists: the gate runs once (a started run that did not finish stays on "
                     "record as it is)")
    from tt_monai_pack._vendor.tt_med_common.device import open_p150
    samples = make_refs.inputs(g, "gate")
    net = bundle.load_network(make_refs.NAMES[g])
    rec = {"gate": g, "port_commit": commit, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "samples": {}}
    started.parent.mkdir(parents=True, exist_ok=True)
    started.write_text(json.dumps({k: rec[k] for k in ("gate", "port_commit", "started")}, indent=1) + "\n")
    (DEVICE_CACHE / g).mkdir(parents=True, exist_ok=True)
    with open_p150() as dev:
        if g == "swin":
            from tt_monai_pack import swin_plan
            from tt_monai_pack.tt import swin as tt_mod
            tt = tt_mod.TtSwinUNETR(swin_plan.plan_swin_unetr(net, gate.SWIN_ROI), dev)
        else:
            from tt_monai_pack import retina_plan
            from tt_monai_pack.tt import retina as tt_mod
            tt = tt_mod.TtRetinaNet(retina_plan.plan_retinanet(net), dev)
        rec["profile"] = tt.prof.name
        for sample, x in samples:
            t0 = time.perf_counter()
            if g == "swin":
                logits, hs4 = tt(x, with_hs4=True)
                out = {"logits": logits, "hs4": hs4}
            else:
                out = tt(x)
            secs = time.perf_counter() - t0
            path = DEVICE_CACHE / g / f"{sample.replace(':', '_')}.pt"
            torch.save(out, path)
            rec["samples"][sample] = {
                "path": str(path.relative_to(REPO)), "seconds_first_call": secs, "finite": _finite(out),
                "tensor_sha256": {k: refmanifest.tensor_sha256(make_refs.flat(v)) for k, v in out.items()},
                "shapes": {k: [list(t.shape) for t in v] if isinstance(v, list) else list(v.shape)
                           for k, v in out.items()}}
            print(g, sample, f"{secs:.2f} s", flush=True)
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rec["host"] = refmanifest.host_env()
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    rec_path.write_text(json.dumps(rec, indent=1) + "\n")
    print(rec_path.relative_to(REPO))


def _pooled_ref(doc: dict, g: str, output: str, role: str, samples) -> gates_v2.Ref:
    """One Ref for a row: ok only if every sample's entry is ok and its role was made on the canonical host; the
    pooled tensor_sha256 is the sha256 over the concatenated float32 bytes in gate order."""
    if doc.get("hosts", {}).get(role, {}).get("deviations"):
        return gates_v2.Ref("off_canonical")
    tensors = []
    for s in samples:
        r = refmanifest.ref_for(doc, REPO, role=role, sample=f"{s}:{output}", split="gate")
        if r.status != "ok":
            return r
        tensors.append(make_refs.flat(torch.load(REPO / _entry(doc, role, f"{s}:{output}")["path"],
                                                 weights_only=False)[output]))
    return gates_v2.Ref("ok", refmanifest.tensor_sha256(torch.cat([t.flatten() for t in tensors])))


def _entry(doc, role, sample):
    (e,) = [e for e in doc["entries"] if (e["role"], e["sample"], e["split"]) == (role, sample, "gate")]
    return e


def _outputs(paths, keys):
    objs = [torch.load(p, weights_only=False) for p in paths]
    return {k: [o[k] for o in objs] for k in keys}


def _device_outputs(g, samples, keys):
    """(run record, outputs or None, problem or None) of the M3 device run."""
    p = EVID / "m3" / g / "device_run.json"
    if not p.is_file():
        return None, None, "no finished device run record"
    rec = json.loads(p.read_text())
    objs = []
    for s in samples:
        info = rec.get("samples", {}).get(s)
        if info is None:
            return rec, None, f"{s}: no device output"
        path = REPO / info["path"]
        if not path.is_file():
            return rec, None, f"{s}: device output file missing"
        if not info.get("finite"):
            return rec, None, f"{s}: device output not finite"
        obj = torch.load(path, weights_only=False)
        for k in keys:
            if k not in obj or refmanifest.tensor_sha256(make_refs.flat(obj[k])) != info["tensor_sha256"].get(k):
                return rec, None, f"{s}: device output {k} is not the recorded tensor"
        objs.append(obj)
    return rec, {k: [o[k] for o in objs] for k in keys}, None


def score(g: str, out_path: Path | None = None) -> dict:
    """The rows of one gate. A row's references are those of its own output (logits / hs4, cls / box): an output whose
    pooled fp32 or bf16 reference is not ok makes its rows INCONCLUSIVE and leaves the other output's rows alone; a
    device output that is missing, not finite or not the recorded tensor fails the rows."""
    mpath = EVID / "reference_manifests" / g / "reference_manifest.v2.json"
    samples = [s for s, _ in make_refs.inputs(g, "gate")]
    keys = ("logits", "hs4") if g == "swin" else ("cls", "box")
    if mpath.is_file():
        doc = json.loads(mpath.read_text())
        problems = refmanifest.verify(doc, REPO)
        refs_by_output = {o: {r: _pooled_ref(doc, g, o, r, samples) for r in refmanifest.ROLES} for o in keys}
    else:
        doc, problems = {"port_commit": None}, ["no reference manifest"]
        refs_by_output = {o: {r: gates_v2.Ref("missing") for r in refmanifest.ROLES} for o in keys}
    ok = {o: all(ref.status == "ok" for ref in refs_by_output[o].values()) for o in keys}
    stem = [s.replace(":", "_") for s in samples]
    metric_fn = gate.swin_metrics if g == "swin" else gate.lung_metrics

    def filled(d):
        """Outputs whose references are not ok get the same placeholder in every run, so the metric functions run;
        their rows are dropped below."""
        ph = torch.zeros(1, 2, 1, 1, 1)
        return {o: (d[o] if ok[o] else [[ph] if g == "lung" else ph for _ in samples]) for o in keys}

    def own(m):
        return {k: v for k, v in m.items() if ok[OUTPUT_OF[k]]}

    fp32, m_bf16 = None, {}
    if any(ok.values()):
        live = [o for o in keys if ok[o]]
        fp32 = filled(_outputs([make_refs.REFS / g / "fp32" / f"{s}.pt" for s in stem], live))
        m_bf16 = own(metric_fn(fp32, filled(_outputs([make_refs.REFS / g / "bf16" / f"{s}.pt" for s in stem], live))))
    run_rec, dev_out, why = _device_outputs(g, samples, keys)
    m_dev = None
    if dev_out is not None and fp32 is not None:
        try:
            m_dev = own(metric_fn(fp32, filled(dev_out)))
        except ValueError as e:
            why = f"device output rejected: {e}"
    if why:
        print(why)
    by_output = {o: gate.rows(g, m_dev, m_bf16, refs_by_output[o]) for o in keys}
    names = gate.SWIN_ROWS if g == "swin" else gate.LUNG_ROWS
    results = [by_output[OUTPUT_OF[m]][i] for i, m in enumerate(names)]
    verdict = gates_v2.port_verdict(results)
    out = {"gate": g, "verdict": verdict, "port_commit_device": (run_rec or {}).get("port_commit"),
           "port_commit_refs": doc["port_commit"], "manifest_problems": problems, "device_problem": why,
           "device_metrics": m_dev,
           "bf16_metrics": m_bf16,
           "rows": [dataclasses.asdict(r) for r in results],
           "refs": {o: {r: dataclasses.asdict(v) for r, v in d.items()} for o, d in refs_by_output.items()},
           "scored": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    p = out_path or EVID / "m3" / g / "result.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"gate {g}: {verdict}")
    for r in results:
        fmt = (lambda v: "None" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4g}")
        print(f"  {r.key:40s} {r.verdict:12s} d={fmt(r.d_device)} e={fmt(r.e_ref)} bound={fmt(r.bound)} {r.reason}")
    return out


def pack() -> None:
    rows, src = [], {}
    for g in ("swin", "lung"):
        res = json.loads((EVID / "m3" / g / "result.json").read_text())
        src[g] = hashlib.sha256((EVID / "m3" / g / "result.json").read_bytes()).hexdigest()
        rows += [gates_v2.Result(**r) for r in res["rows"]]
    verdict = gates_v2.port_verdict(rows)
    n_pass = sum(r.verdict == "PASS" for r in rows)
    out = {"verdict": verdict, "rows": len(rows), "pass": n_pass, "results_sha256": src}
    (EVID / "m3" / "pack_verdict.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"pack: {verdict} ({n_pass}/{len(rows)} PASS)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("device", "score", "pack"))
    ap.add_argument("--gate", choices=("swin", "lung"))
    ap.add_argument("--out", type=Path, help="score: write the result here instead of m3/<gate>/result.json")
    a = ap.parse_args()
    if a.action == "device":
        device(a.gate)
    elif a.action == "score":
        score(a.gate, a.out)
    else:
        pack()


if __name__ == "__main__":
    main()

"""fp32 and bf16 CPU references of the registered inputs (docs/GATES.md sections 3 and 7 step 3). No metric here.

    source dev/env.sh; source dev/canonical.sh
    python -P code/scripts/make_refs.py run --gate swin --role fp32 --split gate
    python -P code/scripts/make_refs.py manifest --gate swin          # after both roles of the gate split exist

One file per (role, tile or crop) under eval/cache/refs/<gate>/<role>/, with every gated output of that input. A
partial record per (gate, role, split) lists the entries; `manifest` joins the gate split's fp32 and bf16 records into
packaging/evidence/p150/wavefive-r7-9700x/reference_manifests/<gate>/reference_manifest.v2.json. Refuses a dirty checkout and an input
whose tensor differs from eval/cache/inputs/index.json (= docs/GATES_INPUTS.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_monai_pack import bundle, gate  # noqa: E402
from tt_monai_pack._vendor.tt_med_common import refmanifest  # noqa: E402

REPO = bundle.REPO
REFS = REPO / "eval" / "cache" / "refs"
EVID = REPO / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / "reference_manifests"
NAMES = {"swin": bundle.SWIN, "lung": bundle.LUNG}


def head() -> str:
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True,
                           text=True, check=True).stdout.strip()
    if dirty:
        sys.exit(f"dirty checkout:\n{dirty}")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def index_checked() -> dict:
    """eval/cache/inputs/index.json, refused unless its sha256 is the one committed in docs/GATES_INPUTS.md."""
    raw = (REPO / "eval" / "cache" / "inputs" / "index.json").read_bytes()
    m = re.search(r"`eval/cache/inputs/index.json` sha256: `([0-9a-f]{64})`", (REPO / "docs" / "GATES_INPUTS.md").read_text())
    if not m or hashlib.sha256(raw).hexdigest() != m.group(1):
        sys.exit("eval/cache/inputs/index.json is not the index committed in docs/GATES_INPUTS.md")
    return json.loads(raw)


def inputs(g: str, split: str):
    """[(sample, x)] of the registered inputs, in gate order, each checked against the committed index."""
    index = index_checked()[g]
    cases = gate.SWIN_CASES[split] if g == "swin" else gate.LUNG_CASES[split]
    out = []
    for case in cases:
        rec = index[case]
        assert rec["split"] == split, (case, rec["split"])
        for tile, t in rec["tiles"].items():
            obj = torch.load(REPO / t["file"], weights_only=False)
            if refmanifest.tensor_sha256(obj["x"]) != t["tensor_sha256"]:
                sys.exit(f"{case} {tile}: input tensor differs from index.json")
            out.append((f"{case}:{tile}", obj["x"]))
    return out


def outputs(g: str, net, x: torch.Tensor) -> dict:
    """The gated outputs of one forward (fp32 on return)."""
    with torch.inference_mode():
        if g == "swin":
            keep = {}
            h = net.swinViT.register_forward_hook(lambda m, i, o: keep.__setitem__("hs4", o[4].detach()))
            try:
                logits = net(x)
            finally:
                h.remove()
            return {"logits": logits.float(), "hs4": keep["hs4"].float()}
        y = net(x)
        return {"cls": [t.float() for t in y[net.cls_key]], "box": [t.float() for t in y[net.box_reg_key]]}


def flat(v) -> torch.Tensor:
    return torch.cat([t.flatten() for t in v]) if isinstance(v, (list, tuple)) else v


def run(g: str, role: str, split: str) -> None:
    commit = head()
    dtype = torch.float32 if role == "fp32" else torch.bfloat16
    host = refmanifest.host_env()
    if host["deviations"]:
        print("WARNING: off the canonical environment:", host["deviations"], flush=True)
    net = bundle.load_network(NAMES[g], dtype)
    entries, timing = [], {}
    for sample, x in inputs(g, split):
        t0 = time.perf_counter()
        out = outputs(g, net, x.to(dtype))
        timing[sample] = time.perf_counter() - t0
        path = REFS / g / role / f"{sample.replace(':', '_')}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, path)
        for name, v in out.items():
            e = refmanifest.entry(REPO, path, role=role, sample=f"{sample}:{name}", split=split, tensor=flat(v))
            entries.append(e)
        print(f"{g} {role} {sample} {timing[sample]:.1f} s", flush=True)
    rec = {"gate": g, "role": role, "split": split, "port_commit": commit, "host": host, "entries": entries,
           "seconds": timing, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (REFS / g / f"partial.{role}.{split}.json").write_text(json.dumps(rec, indent=1) + "\n")


def manifest(g: str, split: str = "gate") -> None:
    recs = [json.loads((REFS / g / f"partial.{r}.{split}.json").read_text()) for r in refmanifest.ROLES]
    commits = {r["port_commit"] for r in recs}
    if len(commits) != 1:
        sys.exit(f"the roles were made at different commits: {commits}")
    host = recs[0]["host"]
    doc = refmanifest.build(f"monai-pack-p150/{g}", commits.pop(), recs[0]["entries"] + recs[1]["entries"], host)
    doc["seconds"] = {r["role"]: r["seconds"] for r in recs}
    doc["hosts"] = {r["role"]: r["host"] for r in recs}
    problems = refmanifest.verify(doc, REPO)
    out = EVID / g / "reference_manifest.v2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(out.relative_to(REPO), "problems:", problems or "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("run", "manifest"))
    ap.add_argument("--gate", choices=("swin", "lung"), required=True)
    ap.add_argument("--role", choices=refmanifest.ROLES)
    ap.add_argument("--split", choices=("dev", "gate"), default="gate")
    a = ap.parse_args()
    if a.action == "run":
        run(a.gate, a.role, a.split)
    else:
        manifest(a.gate, a.split)


if __name__ == "__main__":
    main()

"""run_gate.score on synthetic references and device outputs (no device, no real data)."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import make_refs  # noqa: E402
import run_gate  # noqa: E402
from tt_monai_pack import gate  # noqa: E402
from tt_monai_pack._vendor.tt_med_common import refmanifest  # noqa: E402


def _setup(tmp_path, monkeypatch, g, make, noise_dev, noise_bf16, bf16_equal=False):
    monkeypatch.setattr(run_gate, "REPO", tmp_path)
    monkeypatch.setattr(run_gate, "EVID", tmp_path / "evid")
    monkeypatch.setattr(make_refs, "REFS", tmp_path / "refs")
    samples = [f"s{i}:A" for i in range(3)]
    monkeypatch.setattr(make_refs, "inputs", lambda gg, split: [(s, None) for s in samples])
    torch.manual_seed(0)
    entries, dev_rec = [], {}
    for s in samples:
        ref = make()
        for role, noise in (("fp32", 0.0), ("bf16", noise_bf16)):
            out = ref if (role == "fp32" or bf16_equal) else {k: _noisy(v, noise) for k, v in ref.items()}
            p = make_refs.REFS / g / role / f"{s.replace(':', '_')}.pt"
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(out, p)
            for k, v in out.items():
                entries.append(refmanifest.entry(tmp_path, p, role=role, sample=f"{s}:{k}", split="gate",
                                                 tensor=make_refs.flat(v)))
        dev = {k: _noisy(v, noise_dev) for k, v in ref.items()}
        p = tmp_path / "dev" / f"{s.replace(':', '_')}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dev, p)
        dev_rec[s] = {"path": str(p.relative_to(tmp_path)), "finite": True,
                      "tensor_sha256": {k: refmanifest.tensor_sha256(make_refs.flat(v)) for k, v in dev.items()}}
    host = {"env": dict(refmanifest.CANONICAL_ENV), "aten_cpu_capability": refmanifest.CANONICAL_CAPABILITY,
            "torch_threads": refmanifest.CANONICAL_THREADS, "torch": refmanifest.CANONICAL_TORCH, "deviations": []}
    doc = refmanifest.build(f"t/{g}", "abc", entries, host)
    doc["hosts"] = {"fp32": host, "bf16": host}
    (tmp_path / "evid" / "reference_manifests" / g).mkdir(parents=True)
    (tmp_path / "evid" / "reference_manifests" / g / "reference_manifest.v2.json").write_text(json.dumps(doc))
    (tmp_path / "evid" / "m3" / g).mkdir(parents=True)
    (tmp_path / "evid" / "m3" / g / "device_run.json").write_text(json.dumps({"port_commit": "abc",
                                                                              "samples": dev_rec}))


def _noisy(v, noise):
    if isinstance(v, list):
        return [t + noise * torch.randn_like(t) for t in v]
    return v + noise * torch.randn_like(v)


def _swin():
    return {"logits": torch.randn(1, 14, 6, 6, 6) * 3, "hs4": torch.randn(1, 8, 3, 3, 3)}


def _lung():
    return {"cls": [torch.randn(1, 3, 4, 4, 4) * 3 - 4, torch.randn(1, 3, 2, 2, 2) * 3 - 4,
                    torch.randn(1, 3, 1, 1, 1) * 3 - 4],
            "box": [torch.randn(1, 18, 4, 4, 4), torch.randn(1, 18, 2, 2, 2), torch.randn(1, 18, 1, 1, 1)]}


@pytest.mark.parametrize("g,make,rows", [("swin", _swin, 6), ("lung", _lung, 5)])
def test_score_pass_and_fail(tmp_path, monkeypatch, g, make, rows):
    _setup(tmp_path, monkeypatch, g, make, noise_dev=0.001, noise_bf16=0.01)
    out = run_gate.score(g)
    assert len(out["rows"]) == rows and out["verdict"] == "PASS", out["rows"]
    _setup(tmp_path / "b", monkeypatch, g, make, noise_dev=0.05, noise_bf16=0.01)
    out = run_gate.score(g)
    assert out["verdict"] == "FAIL"


def test_score_no_data_when_bf16_equals_fp32(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "swin", _swin, noise_dev=0.001, noise_bf16=0.0, bf16_equal=True)
    out = run_gate.score("swin")
    assert {r["verdict"] for r in out["rows"]} == {"NO-DATA"}


def test_score_inconclusive_on_tampered_ref(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "lung", _lung, noise_dev=0.001, noise_bf16=0.01)
    p = make_refs.REFS / "lung" / "bf16" / "s1_A.pt"
    torch.save({"cls": [t * 0 for t in torch.load(p)["cls"]], "box": torch.load(p)["box"]}, p)
    out = run_gate.score("lung")
    assert {r["verdict"] for r in out["rows"]} == {"INCONCLUSIVE"}


def test_output_map_covers_rows():
    assert set(run_gate.OUTPUT_OF) == set(gate.SWIN_ROWS) | set(gate.LUNG_ROWS)


def test_score_fails_on_missing_device_output(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "swin", _swin, noise_dev=0.001, noise_bf16=0.01)
    (tmp_path / "dev" / "s2_A.pt").unlink()
    out = run_gate.score("swin")
    assert {r["verdict"] for r in out["rows"]} == {"FAIL"} and "missing" in out["device_problem"]


def test_score_fails_without_device_record(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "lung", _lung, noise_dev=0.001, noise_bf16=0.01)
    (tmp_path / "evid" / "m3" / "lung" / "device_run.json").unlink()
    out = run_gate.score("lung")
    assert {r["verdict"] for r in out["rows"]} == {"FAIL"}


def test_score_inconclusive_on_missing_ref_file(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "swin", _swin, noise_dev=0.001, noise_bf16=0.01)
    (make_refs.REFS / "swin" / "bf16" / "s0_A.pt").unlink()
    out = run_gate.score("swin")
    assert {r["verdict"] for r in out["rows"]} == {"INCONCLUSIVE"}


def test_index_must_match_committed_hash(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(make_refs, "REPO", tmp_path)
    (tmp_path / "eval" / "cache" / "inputs").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    raw = b'{"swin": {}}'
    (tmp_path / "eval" / "cache" / "inputs" / "index.json").write_bytes(raw)
    (tmp_path / "docs" / "GATES_INPUTS.md").write_text(
        f"`eval/cache/inputs/index.json` sha256: `{hashlib.sha256(raw).hexdigest()}`\n")
    assert make_refs.index_checked() == {"swin": {}}
    (tmp_path / "eval" / "cache" / "inputs" / "index.json").write_bytes(b'{"swin": {"x": 1}}')
    with pytest.raises(SystemExit):
        make_refs.index_checked()


def test_committed_index_hash_is_present():
    text = (Path(__file__).resolve().parents[3] / "docs" / "GATES_INPUTS.md").read_text()
    import re
    assert re.search(r"`eval/cache/inputs/index.json` sha256: `[0-9a-f]{64}`", text)


def test_missing_output_ref_leaves_other_output_rows(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "swin", _swin, noise_dev=0.001, noise_bf16=0.01)
    p = run_gate.EVID / "reference_manifests" / "swin" / "reference_manifest.v2.json"
    doc = json.loads(p.read_text())
    doc["entries"] = [e for e in doc["entries"] if not (e["role"] == "bf16" and e["sample"].endswith(":hs4"))]
    p.write_text(json.dumps(doc))
    out = run_gate.score("swin")
    v = {r["key"].split("/")[-1]: r["verdict"] for r in out["rows"]}
    assert v["hs4_pcc"] == v["hs4_nrmse"] == "INCONCLUSIVE"
    assert {v[k] for k in ("logits_pcc", "logits_nrmse", "label_agreement", "organ_dice")} == {"PASS"}


def test_missing_manifest_is_inconclusive(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "lung", _lung, noise_dev=0.001, noise_bf16=0.01)
    (run_gate.EVID / "reference_manifests" / "lung" / "reference_manifest.v2.json").unlink()
    out = run_gate.score("lung")
    assert {r["verdict"] for r in out["rows"]} == {"INCONCLUSIVE"}

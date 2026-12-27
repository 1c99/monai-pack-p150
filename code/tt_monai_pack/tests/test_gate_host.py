"""docs/GATES.md section 10 equals gate.CONSTANTS; the gate metrics on small synthetic tensors."""
import json
import math
import re

import pytest
import torch

from tt_monai_pack import gate
from tt_monai_pack.bundle import REPO
from tt_monai_pack._vendor.tt_med_common import gates_v2


def _doc_constants():
    text = (REPO / "docs" / "GATES.md").read_text()
    block = text.split("## 10. Constants")[1]
    return json.loads(re.search(r"```json\n(.*?)\n```", block, re.S).group(1))


def test_constants_match_doc():
    assert _doc_constants() == json.loads(json.dumps(gate.CONSTANTS))


def test_row_types():
    want = {"logits_pcc": "similarity", "logits_nrmse": "relative_error", "hs4_pcc": "similarity",
            "hs4_nrmse": "relative_error", "label_agreement": "agreement", "organ_dice": "agreement",
            "cls_logits_pcc": "similarity", "cls_logits_nrmse": "relative_error", "box_reg_pcc": "similarity",
            "box_reg_nrmse": "relative_error", "top100_prob_abs_err": "abs_unitless"}
    assert {m: gates_v2.metric_type(m) for m in gate.SWIN_ROWS + gate.LUNG_ROWS} == want


def test_tile_starts_and_cut():
    st = gate.tile_starts((250, 240, 80))
    assert st["A"] == (77, 72, 0) and st["B"] == (101, 48, 0)
    vol = torch.arange(250 * 240 * 80, dtype=torch.float32).view(1, 250, 240, 80)
    t = gate.cut(vol, st["A"], (96, 96, 96))
    assert t.shape == (1, 1, 96, 96, 96) and float(t[0, 0, 0, 0, 0]) == float(vol[0, 77, 72, 0])
    assert float(t[0, 0, :, :, 80:].abs().sum()) == 0.0       # zero padding at the end of the short axis


def test_crop_center_start():
    assert gate.crop_center_start((100.7, 30.2, 10.0), (300, 300, 200)) == (36, 0, 0)
    assert gate.crop_center_start((290.0, 150.0, 199.0), (300, 300, 200)) == (172, 86, 136)


def _logits(seed, k=14, shape=(8, 8, 8)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((1, k) + shape, generator=g)


def test_swin_metrics_identity_and_noise():
    ref = {"logits": [_logits(0), _logits(1)], "hs4": [_logits(2, 768, (3, 3, 3)), _logits(3, 768, (3, 3, 3))]}
    m = gate.swin_metrics(ref, ref)
    assert m["logits_pcc"] == pytest.approx(1.0) and m["logits_nrmse"] == 0.0
    assert m["label_agreement"] == 1.0 and m["organ_dice"] == 1.0
    noisy = {k: [t + 0.01 * torch.randn_like(t) for t in v] for k, v in ref.items()}
    m2 = gate.swin_metrics(ref, noisy)
    assert 0.0 < m2["logits_nrmse"] < 0.05 and m2["label_agreement"] < 1.0


def test_swin_metrics_refuses_shape_mismatch():
    ref = {"logits": [_logits(0)], "hs4": [_logits(2, 768, (3, 3, 3))]}
    bad = {"logits": [_logits(0, shape=(8, 8, 4))], "hs4": ref["hs4"]}
    with pytest.raises(ValueError):
        gate.swin_metrics(ref, bad)


def test_lung_metrics():
    def crop(seed):
        return [_logits(seed, 3, (4, 4, 4)), _logits(seed + 1, 3, (2, 2, 2)), _logits(seed + 2, 3, (1, 1, 1))]
    ref = {"cls": [crop(0), crop(10)], "box": [[_logits(20, 18, (4, 4, 4))], [_logits(21, 18, (4, 4, 4))]]}
    m = gate.lung_metrics(ref, ref)
    assert m["top100_prob_abs_err"] == 0.0 and m["cls_logits_nrmse"] == 0.0
    shifted = {"cls": [[t + 0.1 for t in c] for c in ref["cls"]], "box": ref["box"]}
    assert gate.lung_metrics(ref, shifted)["top100_prob_abs_err"] > 0.0


def test_rows_missing_device_fails():
    ok = gates_v2.Ref("ok", "a" * 64)
    ok2 = gates_v2.Ref("ok", "b" * 64)
    bf16 = {m: (0.999 if "pcc" in m or "agreement" in m or "dice" in m else 0.01) for m in gate.SWIN_ROWS}
    res = gate.rows("swin", None, bf16, {"fp32": ok, "bf16": ok2})
    assert [r.verdict for r in res] == ["FAIL"] * len(gate.SWIN_ROWS)
    dev = dict(bf16)
    dev["logits_nrmse"] = math.nan
    res = gate.rows("swin", dev, bf16, {"fp32": ok, "bf16": ok2})
    assert {r.key.split("/")[-1]: r.verdict for r in res}["logits_nrmse"] == "FAIL"
    assert gates_v2.port_verdict(res) == "FAIL"

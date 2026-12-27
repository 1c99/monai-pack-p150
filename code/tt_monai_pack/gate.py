"""The M3 accuracy gates of docs/GATES.md: constants, inputs, metrics and rows. Pre-registered; do not edit after M3.

Two gates, one per bundle, each with the project's v2 rule (`tt_med_common.gates_v2`): a row passes iff
d_device <= 1.5 * e_ref + floor(type), e_ref the distance of the bf16 CPU run from the fp32 CPU run.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import torch

from ._vendor.tt_med_common import gates_v2, metrics

K = gates_v2.K
FLOORS = dict(gates_v2.FLOORS)

# --- Swin UNETR (swin_unetr_btcv_segmentation) ------------------------------------------------------------------------
SWIN_ROWS = ("logits_pcc", "logits_nrmse", "hs4_pcc", "hs4_nrmse", "label_agreement", "organ_dice")
SWIN_ROI = (96, 96, 96)
SWIN_TILE_OFFSET_B = (24, -24, 24)
SWIN_CASES = {
    "dev": ["msd:spleen_2", "totalseg:s0235"],
    "gate": ["msd:spleen_7", "msd:spleen_11", "totalseg:s0450"],
}
SWIN_ORGANS = tuple(range(1, 14))   # BTCV classes 1..13 (0 = background)

# --- RetinaNet (lung_nodule_ct_detection) ------------------------------------------------------------------------------
LUNG_ROWS = ("cls_logits_pcc", "cls_logits_nrmse", "box_reg_pcc", "box_reg_nrmse", "top100_prob_abs_err")
LUNG_CROP = (128, 128, 64)
LUNG_TOPK = 100
LUNG_CASES = {
    "dev": ["totalseg:s0753"],
    "gate": ["totalseg:s0735", "totalseg:s0802", "totalseg:s0829", "totalseg:s1176"],
}
RIGHT_LUNG = ("lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right")

CONSTANTS = {
    "K": K,
    "floors": {k: FLOORS[k] for k in ("similarity", "agreement", "relative_error", "abs_unitless")},
    "swin": {"rows": list(SWIN_ROWS), "roi": list(SWIN_ROI), "tile_offset_b": list(SWIN_TILE_OFFSET_B),
             "cases": SWIN_CASES, "organs": list(SWIN_ORGANS)},
    "lung": {"rows": list(LUNG_ROWS), "crop": list(LUNG_CROP), "topk": LUNG_TOPK, "cases": LUNG_CASES,
             "crop_center": list(RIGHT_LUNG)},
}


# --- inputs ------------------------------------------------------------------------------------------------------------

def tile_starts(shape: Sequence[int], roi: Sequence[int] = SWIN_ROI, offset=SWIN_TILE_OFFSET_B) -> Dict[str, tuple]:
    """Tile A: the centre window (start (size - roi) // 2 per axis, on the volume zero-padded at the end of any axis
    shorter than roi). Tile B: A's start plus `offset`, clipped to [0, size - roi]."""
    size = [max(s, r) for s, r in zip(shape, roi)]
    a = tuple((s - r) // 2 for s, r in zip(size, roi))
    b = tuple(min(max(v + o, 0), s - r) for v, o, s, r in zip(a, offset, size, roi))
    return {"A": a, "B": b}


def cut(vol: torch.Tensor, start: Sequence[int], roi: Sequence[int]) -> torch.Tensor:
    """vol [C, X, Y, Z] -> [1, C, *roi]: zero-pad at the end of each short axis, then the window at `start`."""
    pad = []
    for s, r in reversed(list(zip(vol.shape[1:], roi))):
        pad += [0, max(0, r - s)]
    v = torch.nn.functional.pad(vol, pad)
    sl = tuple(slice(a, a + r) for a, r in zip(start, roi))
    return v[(slice(None),) + sl].unsqueeze(0).contiguous()


def crop_center_start(mask_centroid: Sequence[float], shape: Sequence[int], crop: Sequence[int] = LUNG_CROP):
    """Crop start so its centre is the centroid (rounded down), clipped into the volume (zero-padded when short)."""
    size = [max(s, c) for s, c in zip(shape, crop)]
    return tuple(min(max(int(math.floor(m)) - c // 2, 0), s - c) for m, c, s in zip(mask_centroid, crop, size))


# --- metrics -----------------------------------------------------------------------------------------------------------

def _pooled(xs: List[torch.Tensor]) -> torch.Tensor:
    return torch.cat([x.double().flatten() for x in xs])


def label_agreement(ref: List[torch.Tensor], run: List[torch.Tensor]) -> float:
    """Fraction of voxels, over all tiles, whose argmax over classes equals ref's. Inputs [1, K, *roi] logits."""
    same = total = 0
    for r, x in zip(ref, run):
        a, b = r.argmax(1), x.argmax(1)
        same += int((a == b).sum())
        total += a.numel()
    return same / total


def organ_dice(ref: List[torch.Tensor], run: List[torch.Tensor], organs=SWIN_ORGANS) -> float:
    """Mean over organs of the Dice of the run's and ref's argmax masks, each organ's masks pooled over all tiles;
    organs absent from both are skipped (1.0 if every organ is absent)."""
    vals = []
    for k in organs:
        a = torch.cat([(r.argmax(1) == k).flatten() for r in ref])
        b = torch.cat([(x.argmax(1) == k).flatten() for x in run])
        d = metrics.dice(a.numpy(), b.numpy(), empty=None)
        if d is not None:
            vals.append(d)
    return sum(vals) / len(vals) if vals else 1.0


def swin_metrics(ref: Dict[str, List[torch.Tensor]], run: Dict[str, List[torch.Tensor]]) -> Dict[str, float]:
    """ref/run: {'logits': [tile logits], 'hs4': [tile hs4]} in the gate's tile order."""
    _check(ref, run, ("logits", "hs4"))
    return {
        "logits_pcc": metrics.pcc(_pooled(ref["logits"]), _pooled(run["logits"])),
        "logits_nrmse": metrics.nrmse(_pooled(ref["logits"]), _pooled(run["logits"])),
        "hs4_pcc": metrics.pcc(_pooled(ref["hs4"]), _pooled(run["hs4"])),
        "hs4_nrmse": metrics.nrmse(_pooled(ref["hs4"]), _pooled(run["hs4"])),
        "label_agreement": label_agreement(ref["logits"], run["logits"]),
        "organ_dice": organ_dice(ref["logits"], run["logits"]),
    }


def top_prob_abs_err(ref_cls: List[List[torch.Tensor]], run_cls: List[List[torch.Tensor]], k: int = LUNG_TOPK) -> float:
    """Per crop: the k anchors with the highest ref sigmoid probability over all levels (ties by index); the mean
    |p_run - p_ref| at those anchors; then the mean over crops."""
    vals = []
    for r_levels, x_levels in zip(ref_cls, run_cls):
        pr = torch.sigmoid(torch.cat([t.double().flatten() for t in r_levels]))
        px = torch.sigmoid(torch.cat([t.double().flatten() for t in x_levels]))
        if pr.shape != px.shape:
            return float("nan")
        idx = torch.argsort(-pr, stable=True)[:k]
        vals.append(float((px[idx] - pr[idx]).abs().mean()))
    return sum(vals) / len(vals)


def lung_metrics(ref: Dict[str, List[List[torch.Tensor]]], run: Dict[str, List[List[torch.Tensor]]]) -> Dict[str, float]:
    """ref/run: {'cls': [per crop: [level tensors]], 'box': [...]} in the gate's crop order."""
    _check(ref, run, ("cls", "box"))

    def flat(d, key):
        return [t for crop in d[key] for t in crop]
    return {
        "cls_logits_pcc": metrics.pcc(_pooled(flat(ref, "cls")), _pooled(flat(run, "cls"))),
        "cls_logits_nrmse": metrics.nrmse(_pooled(flat(ref, "cls")), _pooled(flat(run, "cls"))),
        "box_reg_pcc": metrics.pcc(_pooled(flat(ref, "box")), _pooled(flat(run, "box"))),
        "box_reg_nrmse": metrics.nrmse(_pooled(flat(ref, "box")), _pooled(flat(run, "box"))),
        "top100_prob_abs_err": top_prob_abs_err(ref["cls"], run["cls"]),
    }


def _check(ref, run, keys):
    for key in keys:
        if key not in run or len(run[key]) != len(ref[key]):
            raise ValueError(f"run output {key!r} missing or with a different item count")
        for a, b in zip(_items(ref[key]), _items(run[key])):
            if tuple(a.shape) != tuple(b.shape):
                raise ValueError(f"{key}: shape {tuple(b.shape)} != reference {tuple(a.shape)}")


def _items(xs):
    for x in xs:
        if isinstance(x, (list, tuple)):
            yield from x
        else:
            yield x


# --- rows --------------------------------------------------------------------------------------------------------------

def rows(gate: str, device: Dict[str, float] | None, bf16: Dict[str, float], refs: Dict[str, gates_v2.Ref]):
    """gates_v2 results of one gate. device None (or a missing / non-finite value) fails the row. refs: role -> Ref."""
    names = SWIN_ROWS if gate == "swin" else LUNG_ROWS
    out = []
    for m in names:
        dv = None if device is None else device.get(m)
        dv = dv if isinstance(dv, (int, float)) and math.isfinite(dv) else None
        out.append(gates_v2.evaluate(gates_v2.Row(f"{gate}/accurate/gate/{m}", m, dv, bf16.get(m),
                                                  refs["fp32"], refs["bf16"])))
    return out

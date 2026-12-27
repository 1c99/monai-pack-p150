"""Make the registered inputs once (docs/GATES.md sections 4.1, 5.1, 7 step 2) into eval/cache/inputs/.

    MSD_SPLEEN_ROOT=... TOTALSEG_ROOT=... NVREASON_CASES=... python code/scripts/make_inputs.py [--split dev|gate|all]

Each tile or crop is one torch file {"x": [1, 1, *roi] float32, "case", "tile", "start", "volume_shape"}. index.json
records the sha256 of every source file, of every preprocessed volume (as float32 bytes) and of every input file and
tensor. No model runs here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_monai_pack import bundle, cases, gate  # noqa: E402
from tt_monai_pack._vendor.tt_med_common.refmanifest import file_sha256, tensor_sha256  # noqa: E402

OUT = bundle.REPO / "eval" / "cache" / "inputs"


def _save(path: Path, obj: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)
    return {"file": path.relative_to(bundle.REPO).as_posix(), "sha256": file_sha256(path),
            "tensor_sha256": tensor_sha256(obj["x"]), "start": list(obj["start"])}


def swin_inputs(split: str, index: dict) -> None:
    pre = bundle.preprocessing_for(bundle.SWIN)
    for case in gate.SWIN_CASES[split]:
        src = cases.ct_path(case)
        vol = pre({"image": str(src)})["image"].as_tensor().float()
        rec = {"split": split, "source": cases.source_label(src), "source_sha256": file_sha256(src),
               "volume_shape": list(vol.shape), "volume_tensor_sha256": tensor_sha256(vol), "tiles": {}}
        for tile, start in gate.tile_starts(vol.shape[1:]).items():
            x = gate.cut(vol, start, gate.SWIN_ROI)
            obj = {"x": x, "case": case, "tile": tile, "start": start, "volume_shape": tuple(vol.shape)}
            rec["tiles"][tile] = _save(OUT / "swin" / f"{case.replace(':', '_')}_{tile}.pt", obj)
        index["swin"][case] = rec
        print("swin", case, rec["volume_shape"], {t: v["start"] for t, v in rec["tiles"].items()}, flush=True)


def _right_lung_centroid(case: str, image_shape) -> tuple:
    from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged, Orientationd, Spacingd
    pixdim, _ = bundle.spacing(bundle.LUNG)
    keys = list(gate.RIGHT_LUNG)
    t = Compose([LoadImaged(keys=keys), EnsureChannelFirstd(keys=keys), Orientationd(keys=keys, axcodes="RAS"),
                 Spacingd(keys=keys, pixdim=pixdim, mode="nearest")])
    d = t({k: str(cases.mask_path(case, k)) for k in keys})
    m = torch.zeros(d[keys[0]].shape[1:], dtype=torch.bool)
    for k in keys:
        if tuple(d[k].shape[1:]) != tuple(image_shape):
            raise ValueError(f"{case}: mask grid {tuple(d[k].shape[1:])} != image grid {tuple(image_shape)}")
        m |= d[k].as_tensor()[0] > 0.5
    idx = torch.nonzero(m).double()
    return tuple(float(v) for v in idx.mean(0)), int(m.sum())


def lung_inputs(split: str, index: dict) -> None:
    pre = bundle.preprocessing_for(bundle.LUNG)
    for case in gate.LUNG_CASES[split]:
        src = cases.ct_path(case)
        vol = pre({"image": str(src)})["image"].as_tensor().float()
        rec = {"split": split, "source": cases.source_label(src), "source_sha256": file_sha256(src),
               "volume_shape": list(vol.shape), "volume_tensor_sha256": tensor_sha256(vol), "tiles": {}}
        if split == "gate":
            centroid, voxels = _right_lung_centroid(case, vol.shape[1:])
            start = gate.crop_center_start(centroid, vol.shape[1:])
            rec["right_lung"] = {"centroid": centroid, "voxels": voxels,
                                 "masks": {k: {"source": cases.source_label(cases.mask_path(case, k)),
                                               "sha256": file_sha256(cases.mask_path(case, k))}
                                           for k in gate.RIGHT_LUNG}}
        else:
            size = [max(s, c) for s, c in zip(vol.shape[1:], gate.LUNG_CROP)]
            start = tuple((s - c) // 2 for s, c in zip(size, gate.LUNG_CROP))
        x = gate.cut(vol, start, gate.LUNG_CROP)
        obj = {"x": x, "case": case, "tile": "crop", "start": start, "volume_shape": tuple(vol.shape)}
        rec["tiles"]["crop"] = _save(OUT / "lung" / f"{case.replace(':', '_')}_crop.pt", obj)
        index["lung"][case] = rec
        print("lung", case, rec["volume_shape"], start, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "gate", "all"), default="all")
    a = ap.parse_args()
    for name in bundle.BUNDLES:
        bundle.check_files(name)
    index_path = OUT / "index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {"swin": {}, "lung": {}}
    import monai
    index["monai"] = monai.__version__
    index["torch"] = torch.__version__
    for split in (("dev", "gate") if a.split == "all" else (a.split,)):
        swin_inputs(split, index)
        lung_inputs(split, index)
    OUT.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=1) + "\n")
    print("index", index_path.relative_to(bundle.REPO), file_sha256(index_path))


if __name__ == "__main__":
    main()

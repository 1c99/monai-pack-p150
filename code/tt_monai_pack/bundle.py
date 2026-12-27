"""The two pinned MONAI Model Zoo bundles: their own network_def and preprocessing, through MONAI's ConfigParser.

The networks are MONAI's classes built from the bundle's configs/inference.json, with models/model.pt loaded strictly.
Nothing here re-implements MONAI: this is the reference side of every comparison (docs/GATES.md section 3).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import torch

REPO = Path(__file__).resolve().parents[2]
SWIN = "swin_unetr_btcv_segmentation"
LUNG = "lung_nodule_ct_detection"
BUNDLES = (SWIN, LUNG)


def bundles_dir() -> Path:
    return Path(os.environ.get("MONAI_PACK_BUNDLES", REPO / "refs" / "bundles"))


def bundle_dir(name: str) -> Path:
    if name not in BUNDLES:
        raise KeyError(name)
    return bundles_dir() / name


def lock() -> dict:
    return json.loads((REPO / "upstream.lock.json").read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_files(name: str) -> None:
    """Every pinned file of the bundle is present with its upstream.lock.json sha256 (raises otherwise)."""
    entry = lock()["bundles"][name]
    bad = [rel for rel, e in entry["files"].items() if sha256(bundle_dir(name) / rel) != e["sha256"]]
    if bad:
        raise RuntimeError(f"{name}: files differ from upstream.lock.json: {bad}")


def parser(name: str):
    from monai.bundle import ConfigParser
    p = ConfigParser()
    p.read_config(str(bundle_dir(name) / "configs" / "inference.json"))
    p["bundle_root"] = str(bundle_dir(name))
    return p


def load_network(name: str, dtype: torch.dtype = torch.float32, check: bool = True):
    """The bundle's network_def, model.pt loaded strictly, eval mode, on the CPU, in `dtype`."""
    if check:
        check_files(name)
    net = parser(name).get_parsed_content("network_def", instantiate=True)
    sd = torch.load(bundle_dir(name) / "models" / "model.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    return net.eval().to(dtype)


def preprocessing(name: str, reader: Optional[str] = None, enable_spacing: bool = False):
    """The bundle's `preprocessing` Compose (one instance; MONAI's Invertd needs the same instance later).

    reader: the reader of every LoadImaged (docs/GATES.md section 2: NibabelReader for `swin`).
    enable_spacing: turn on a Spacingd the bundle disables (the `lung` bundle's resampled-LUNA16 default)."""
    p = parser(name)
    cfg = p.get("preprocessing")
    for t in cfg["transforms"]:
        if reader is not None and t["_target_"] == "LoadImaged":
            t["reader"] = reader
        if enable_spacing and t["_target_"] == "Spacingd":
            t["_disabled_"] = False
    p["preprocessing"] = cfg
    return p.get_parsed_content("preprocessing", instantiate=True)


def preprocessing_for(name: str):
    """The preprocessing docs/GATES.md section 2 registers for each gate."""
    if name == SWIN:
        return preprocessing(SWIN, reader="NibabelReader")
    return preprocessing(LUNG, enable_spacing=True)


def spacing(name: str):
    """(pixdim, mode) of the bundle's Spacingd."""
    for t in parser(name).get("preprocessing")["transforms"]:
        if t["_target_"] == "Spacingd":
            return tuple(t["pixdim"]), t.get("mode", "bilinear")
    raise KeyError("Spacingd")

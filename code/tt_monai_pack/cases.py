"""Where each registered case lives on the test PC (docs/GATES.md section 2). Paths come from the environment, so no
host path is committed: MSD_SPLEEN_ROOT (Task09_Spleen), TOTALSEG_ROOT (TotalSegmentator eval_cts), NVREASON_CASES."""
from __future__ import annotations

import os
from pathlib import Path


def ct_path(case: str) -> Path:
    kind, cid = case.split(":")
    if kind == "msd":
        root = Path(os.environ["MSD_SPLEEN_ROOT"])
        for sub in ("imagesTs", "imagesTr"):
            p = root / sub / f"{cid}.nii.gz"
            if p.is_file():
                return p
        raise FileNotFoundError(case)
    if kind == "totalseg":
        p = Path(os.environ["TOTALSEG_ROOT"]) / cid / "ct.nii.gz"
        if p.is_file():
            return p
        p = Path(os.environ["NVREASON_CASES"]) / f"totalseg_{cid}_ct.nii.gz"
        if p.is_file():
            return p
        raise FileNotFoundError(case)
    raise KeyError(case)


def mask_path(case: str, structure: str) -> Path:
    kind, cid = case.split(":")
    assert kind == "totalseg"
    return Path(os.environ["TOTALSEG_ROOT"]) / cid / "segmentations" / f"{structure}.nii.gz"


def source_label(path: Path) -> str:
    """A path label without the machine's directories: the last two (msd) or three (totalseg) parts."""
    parts = path.parts
    return "/".join(parts[-3:]) if "segmentations" in parts else "/".join(parts[-2:])

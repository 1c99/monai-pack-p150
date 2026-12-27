**Research use only. Not a medical device. Not for diagnosis or treatment.**

# MONAI Swin UNETR and 3D RetinaNet on Tenstorrent p150a

Two MONAI Model Zoo bundles on one Tenstorrent Blackhole p150a, natively in TTNN. Swin UNETR segments 13 abdominal organs in CT, and a 3D RetinaNet proposes lung nodule boxes, with MONAI's own networks in fp32 on the CPU as the reference.

**Accuracy checks (device against CPU fp32):** Swin UNETR 6/6 rows PASS. 3D RetinaNet 5/5 rows PASS, with thin margins: `box_reg_pcc` is at 99.9 % of its bound, and 3 rows pass only through the floor.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/monai-pack-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/monai-pack-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#validation)

## What it does

- `swin_unetr_btcv_segmentation` 0.6.0 runs Swin UNETR on 96^3 CT tiles: patch embedding, 4 Swin stages with shifted-window attention and patch merging, and the UNETR decoder, all on the card. Out come 14 class logits per voxel (13 organs and background). MONAI's sliding-window inferer covers a whole volume from the host.
- `lung_nodule_ct_detection` 0.6.11 runs a 3D RetinaNet (ResNet-50 layers 1 and 2, FPN, classification and box heads on 3 levels) on the card. Anchors, box decoding and NMS stay on the host in MONAI's `RetinaNetDetector`.
- Both read the bundles' own `models/model.pt` strictly into MONAI's `network_def` and run the bundles' own preprocessing, with two recorded changes to how a NIfTI file is read ([docs/GATES.md](docs/GATES.md) section 2). The CPU reference is MONAI's module with the same weights.
- Runs every op of both networks on the card, except data movement on the host such as layout folds and channel padding ([docs/OP_MAP.md](docs/OP_MAP.md)).
- Has two precision profiles per network. The gates measured `accurate`, the default, with fp32 accumulation. `fast` ran once on development inputs and has no gate result.

## Results on Tenstorrent p150a

| measurement | p150a |
| --- | --- |
| Swin UNETR, one 96^3 tile, end to end: from the fp32 input in memory to the fp32 logits in memory, including the transfers to and from the card (median) | 176.7 ms |
| Swin UNETR, the same tile, device forward alone (median) | 160.0 ms |
| RetinaNet, one 128 x 128 x 64 crop, end to end: from the fp32 input in memory to the fp32 head outputs in memory, including the transfers to and from the card (median) | 79.5 ms |
| RetinaNet, the same crop, device forward alone (median) | 62.7 ms |

Measured on one Tenstorrent Blackhole p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5), tt-metal v0.81.0-rc1 `18b718f8`, batch 1, on 2026-12-25. Source: [`SPEED.md`](packaging/evidence/p150/wavefive-r7-9700x/remeasure-2026-12-25/SPEED.md). One CPU core was busy with an unrelated job during the runs. Swin UNETR whole volumes and the 512 x 512 x 192 RetinaNet window were not measured on a quiet host.

## Quickstart

Install on a host with a p150a, inside tt-metal's Python environment (tt-metal v0.81.0-rc1 at `18b718f8`, with `TT_METAL_HOME` set). The fetch script puts the two bundles in `refs/bundles/` and checks every sha256.

```bash
git clone https://github.com/1c99/monai-pack-p150
cd monai-pack-p150
pip install -e ".[test]"
dev/fetch_upstream.sh
```

Run the host tests (no card needed).

```bash
python -m pytest -q -m "not device"
```

Compare each network on the card with MONAI's fp32 forward on the CPU, on a seeded random input. Each script prints a stage table and timings.

```bash
python -P code/scripts/swin_dev.py --input random:0
python -P code/scripts/retina_dev.py --input random:0
```

Segment the abdominal organs of one CT volume with the bundle's inferer settings.

```python
import torch
from monai.inferers import SlidingWindowInferer
from tt_monai_pack import bundle, gate, swin_plan
from tt_monai_pack._vendor.tt_med_common.device import open_p150
from tt_monai_pack.tt.swin import TtSwinUNETR

net = bundle.load_network(bundle.SWIN)                # MONAI SwinUNETR, bundle weights, fp32
x = bundle.preprocessing_for(bundle.SWIN)({"image": "ct.nii.gz"})["image"].unsqueeze(0)
inferer = SlidingWindowInferer(roi_size=gate.SWIN_ROI, sw_batch_size=1, overlap=0.5, mode="constant")
with open_p150() as dev, torch.inference_mode():
    tt = TtSwinUNETR(swin_plan.plan_swin_unetr(net, gate.SWIN_ROI), dev)
    logits = inferer(x, lambda b: tt(b.float()))        # [1, 14, X, Y, Z]
labels = logits.argmax(1)                               # organ index per voxel, 0 = background
```

## Validation

Each gate compares the p150a with the bundle's MONAI network in fp32 on a CPU, on the same input. A row passes when the p150a is at most 1.5 times as far from fp32 as a bf16 CPU run is, plus a small floor. Both gates, their inputs (6 Swin UNETR tiles from 3 CT cases, 4 RetinaNet crops from 4 CT cases) and their bounds were committed in [docs/GATES.md](docs/GATES.md) before any device code existed. The columns are distances from fp32, lower is closer. The runs on record: [docs/M3.md](docs/M3.md).

**Pack verdict: PASS, 11 of 11 rows PASS** ([`m3/pack_verdict.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/pack_verdict.json)).

**Gate `swin`, Swin UNETR, 6 tiles, profile `accurate`: PASS** (6 PASS of 6 rows; [`m3/swin/result.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/swin/result.json)).

| row | verdict | p150a | bf16 CPU | bound | p150a / bound |
| --- | --- | --- | --- | --- | --- |
| `logits_pcc` | PASS | 1.773e-05 | 2.302e-05 | 4.453e-05 | 39.8 % |
| `logits_nrmse` | PASS | 0.00613 | 0.006818 | 0.01223 | 50.1 % |
| `hs4_pcc` | PASS | 4.139e-06 | 9.383e-06 | 2.407e-05 | 17.2 % |
| `hs4_nrmse` | PASS | 0.002877 | 0.004332 | 0.008498 | 33.9 % |
| `label_agreement` | PASS | 0.0003321 | 0.0004502 | 0.001675 | 19.8 % |
| `organ_dice` | PASS | 0.002348 | 0.003865 | 0.006797 | 34.5 % |

- The p150a is closer to fp32 than the bf16 CPU run on every scored row.
- No row needs the floor to pass.
- `logits_nrmse` is closest to its bound, at 50.14 % of it.

**Gate `lung`, RetinaNet, 4 crops, profile `accurate`: PASS** (5 PASS of 5 rows; [`m3/lung/result.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/lung/result.json)).

| row | verdict | p150a | bf16 CPU | bound | p150a / bound |
| --- | --- | --- | --- | --- | --- |
| `cls_logits_pcc` | PASS | 4.719e-05 | 2.691e-05 | 5.036e-05 | 93.7 % |
| `cls_logits_nrmse` | PASS | 0.01133 | 0.008729 | 0.01509 | 75.1 % |
| `box_reg_pcc` | PASS | 2.387e-05 | 9.268e-06 | 2.39e-05 | 99.9 % |
| `box_reg_nrmse` | PASS | 0.007647 | 0.004352 | 0.008527 | 89.7 % |
| `top100_prob_abs_err` | PASS | 0.001607 | 0.001614 | 0.00442 | 36.3 % |

- The p150a is further from fp32 than the bf16 CPU run on `cls_logits_pcc` (d/e = 1.75), `cls_logits_nrmse` (d/e = 1.30), `box_reg_pcc` (d/e = 2.58), `box_reg_nrmse` (d/e = 1.76). Here d/e is the device's error divided by the bf16 reference error.
- Rows that pass only through the floor (p150a distance above 1.5 times the bf16 distance): `cls_logits_pcc`, `box_reg_pcc`, `box_reg_nrmse`.
- `box_reg_pcc` is closest to its bound, at 99.87 % of it.

**The `lung` margins are thin.** `box_reg_pcc` sits at 99.87 % of its bound, and the rows listed above pass only through the floor. The verdict is PASS as registered. A change to the convolution path can turn these rows to FAIL. The cause was not investigated. One untested hypothesis is the precision of the sum across input-channel blocks in the 256-channel head convolutions.

**After the `swin` score.** The scorer's handling of missing data changed (OpenAI Codex review 2). The same records, re-scored with the new scorer into a separate file, give identical rows ([`m3/swin/rescore_check_63fbd66.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/swin/rescore_check_63fbd66.json)). `m3/swin/result.json` is the original score.

**Reference manifests.** The two v2 reference manifests are in [`reference_manifests/`](packaging/evidence/p150/wavefive-r7-9700x/reference_manifests). They were written and scored under `refs/<gate>/` in the development tree and moved afterwards, byte for byte, because this repository's publishing rules keep every `refs/` path out. Each `m3/<gate>/result.json` also keeps the status and sha256 of the fp32 and bf16 reference outputs it scored.

## Limitations

- The `lung` gate passed with thin margins. Its cause is not known, and any change to the convolution path needs a fresh gate run.
- The gates measure agreement with the CPU, not the bundles' accuracy. No BTCV or LUNA16 data was used. Swin UNETR organ Dice against TotalSegmentator masks on one CT, mean over 12 organs: fp32 0.7562, p150a 0.7570. TotalSegmentator defines its labels differently from BTCV, so this is an indication only. The RetinaNet crops have no nodule labels, so only box agreement with fp32 is reported ([`m3/reported/detector.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/reported/detector.json)).
- Preprocessing changes (GATES.md section 2). Swin UNETR reads NIfTI with `NibabelReader` instead of the bundle's `ITKReader`. The lung detector turns on `Spacingd`, because these CTs are not resampled LUNA16 files. The p150a and both CPU references read the same preprocessed inputs, so each gate row compares like with like. The bundles' own pipelines can give different inputs, and so different Dice reports.
- Host side. Window cutting and blending (MONAI's inferers), anchors, box decoding and NMS run on the host. The gates do not cover the detector's post-processing or the bundle's 512 x 512 x 192 detection window.
- Batch 1 and one p150a only. The `fast` profiles have no gate result.

## Citation

Cite the upstream work: A. Hatamizadeh et al., "Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images", [arXiv:2201.01266](https://arxiv.org/abs/2201.01266); Y. Tang et al., "Self-Supervised Pre-Training of Swin Transformers for 3D Medical Image Analysis", CVPR 2022, [arXiv:2111.14791](https://arxiv.org/abs/2111.14791); T.-Y. Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017, [arXiv:1708.02002](https://arxiv.org/abs/1708.02002). Bundles: [MONAI/swin_unetr_btcv_segmentation](https://huggingface.co/MONAI/swin_unetr_btcv_segmentation) and [MONAI/lung_nodule_ct_detection](https://huggingface.co/MONAI/lung_nodule_ct_detection) of the MONAI Model Zoo.

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** `dev/fetch_upstream.sh [dir]` downloads the two MONAI Model Zoo bundles from the Hugging Face Hub at pinned commits, about 0.34 GB of configs, docs and `models/model.pt`. It checks the size and sha256 of every file against `upstream.lock.json`. The bundles are [MONAI/swin_unetr_btcv_segmentation](https://huggingface.co/MONAI/swin_unetr_btcv_segmentation) 0.6.0 at `a8d25bd111011a9876b30fd3cc9facdc9e57c496` and [MONAI/lung_nodule_ct_detection](https://huggingface.co/MONAI/lung_nodule_ct_detection) 0.6.11 at `5d768f488cd8b73d7ed6ccac09d10ee955458b8a`. Neither repository is gated.
- **Upstream terms.** Both bundles are Apache-2.0. Each bundle's `configs/metadata.json` and `docs/README.md` say "Copyright (c) MONAI Consortium"; its LICENSE file is the Apache 2.0 text with the copyright line of the template left blank. Both bundles say of themselves "This is an example, not to be used for diagnostic purposes" (`configs/metadata.json`). The bundles name BTCV (Synapse) as the training data of Swin UNETR, and LUNA16 (CC BY 4.0) and LIDC-IDRI (CC BY 3.0) as the training data of the lung nodule detector.
- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)). Third-party attributions are in [NOTICE](NOTICE). The networks and the preprocessing are MONAI 1.6.2's own (Apache-2.0), installed as a dependency.
- **Data.** No CT image, label or patient data is in this repository. The gates used Medical Segmentation Decathlon Task09_Spleen (CC BY-SA 4.0) and TotalSegmentator dataset CTs and masks (Wasserthal et al. 2023, CC BY 4.0), which you download yourself.

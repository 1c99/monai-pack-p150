# monai-pack-p150 accuracy gates (M3): pre-registration

Status: registered 2026-12-25, before any device code of this port exists, before any device run and before any
output of either network on a gate input exists. This file and the constants in `code/tt_monai_pack/gate.py`
(checked by `code/tt_monai_pack/tests/test_gate_host.py`) are fixed. They are not edited after the measured run. The
first complete run of each gate is its result, PASS or FAIL. A rerun is allowed only after an infrastructure fault
(card hang, process killed for memory), and the faulted run is kept in the evidence too. Research use only; not a
medical device. Both bundles say of themselves "This is an example, not to be used for diagnostic purposes".

The rule is the project's v2 rule (`ports/GATES_V2_PREREG.md`, vendored as `tt_med_common.gates_v2`, unchanged): a row
passes iff `d_dev <= 1.5 * e_ref + floor(type)`, with `e_ref` the distance of the bf16 CPU run from the fp32 CPU run
and `d_dev` that of the device run, on the same input. Metric types come from the rule table `METRIC_TYPE_RULES`; no
override file.

## 1. What is gated
Two MONAI Model Zoo bundles (`upstream.lock.json`, Hugging Face `MONAI/*` at the pinned revisions, `models/model.pt`
sha256 there), each bundle's `network_def` with `model.pt` loaded strictly:

| gate | bundle | network | what runs on the card |
|---|---|---|---|
| `swin` | `swin_unetr_btcv_segmentation` 0.6.0 | MONAI `SwinUNETR` (feature 48, 14 classes) | the whole network: patch embedding, 4 Swin stages (window attention, shifted windows, patch merging), the 5 hidden-state LayerNorms, the 10 UNETR conv blocks, the output conv |
| `lung` | `lung_nodule_ct_detection` 0.6.11 | MONAI `RetinaNet` on a 3D ResNet-50 (layers 1-2) + FPN | the whole network: backbone, FPN with its pooled level, both heads on all 3 levels |

The device side is this port on the WAVEFIVE p150a (tt-metal 18b718f8), its default profile at the commit of the M3
run. The profile's settings are fixed before the M3 run from development inputs (section 5) and random inputs only.
Whatever runs on the host runs in fp32 and is data movement only (layout folds, channel padding); it is listed in
docs/OP_MAP.md. Anchor generation, box decoding, score thresholds and NMS of the detector are not part of the network
and stay on the host (MONAI's own code); they are not gated (section 8).

## 2. Preprocessing and data
Each case goes through its bundle's own `preprocessing` (configs/inference.json, MONAI 1.6.2), with two recorded
changes that only decide how a NIfTI file is read:

- `swin`: the bundle names `ITKReader`; `itk` is not installed on the test PC, so `LoadImaged` uses `NibabelReader`.
  The rest is unchanged: EnsureChannelFirstd, Orientationd RAS, Spacingd 1.5 x 1.5 x 2.0 mm bilinear,
  ScaleIntensityRanged -175..250 HU to 0..1 with clip, EnsureTyped.
- `lung`: the bundle's default (`whether_raw_luna16: false`) expects LUNA16 already resampled and disables Spacingd.
  Our CTs are not resampled, so Spacingd 0.703125 x 0.703125 x 1.25 mm (bilinear) is enabled, with the default
  `LoadImaged` of the resampled branch (NIfTI; the raw branch's itkreader targets LUNA16 .mhd files).
  ScaleIntensityRanged -1024..300 HU to 0..1 with clip, EnsureTyped.

The preprocessed tensor is the input of all three runs (section 3), so neither change can move a gate row; both can
move the Dice reports of section 8, which say so.

Data already on the test PC, no new download:
- Medical Segmentation Decathlon Task09_Spleen (CC BY-SA 4.0), the copy of nnunet-resenc-p150.
- TotalSegmentator dataset CTs with their label masks (CC BY 4.0, Wasserthal et al. 2023), the copy of
  totalsegmentator-p150 (`eval_cts/<id>/`); s0753 from the copy of nv-reason-ct-p150 (no masks).

Neither bundle's training data is on the machines: BTCV needs a Synapse login and LUNA16 a separate 120 GB download
(owner actions). None of the cases below is in either bundle's training data as far as the bundle documents say
(BTCV abdomen and LUNA16 / LIDC-IDRI); that is not checked further and does not affect the device-vs-CPU rows.

## 3. The three runs
| run | what runs |
|---|---|
| `fp32` | the bundle's network (`tt_monai_pack.bundle.load_network`), float32, on the WAVEFIVE CPU, `torch.inference_mode` |
| `bf16` | the same module after `.to(torch.bfloat16)`, the input cast to bf16, every op in bf16; outputs cast to fp32 for the metrics (exact) |
| `device` | this port on the p150a from the fp32 input; outputs read back to fp32 |

All three at batch 1, one tile or crop per call. CPU environment: the canonical v2 environment
(`ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2,STRICT`, `ONEDNN_MAX_CPU_ISA=AVX2`, 8 threads, torch 2.11.0+cpu of the
tt-metal Python environment). References go to the git-ignored `eval/cache/` with a `reference_manifest.v2.json`
(`tt_med_common.refmanifest`), one entry per (role, output, sample). Measured before this file (development probe,
random input, 2026-12-25, load average about 10): one 96^3 SwinUNETR window took 4.4 s in fp32 and 1159 s in bf16
on this CPU (the bf16 run used about one core). That is why the gates use tiles and crops, not whole volumes (section 8.1).

## 4. Gate `swin`
### 4.1 Tiles
Per case, the preprocessed volume `[1, X, Y, Z]`, zero-padded at the end of any axis shorter than 96. Tile A is the
window that starts at `(size - 96) // 2` on each axis; tile B starts at A's start plus `(24, -24, 24)`, clipped to
`[0, size - 96]` (`gate.tile_starts`, `gate.cut`). Each tile is `[1, 1, 96, 96, 96]` fp32.

| split | cases | tiles |
|---|---|---|
| development (M1, M2, any choice of device settings) | MSD `spleen_2` (imagesTr), TotalSegmentator `s0235` | A, B |
| gate | MSD `spleen_7`, `spleen_11` (imagesTs), TotalSegmentator `s0450` | A, B: 6 tiles |

Gate order: the cases as listed, then A before B.

### 4.2 Outputs and metrics
- `logits`: the network output `[1, 14, 96, 96, 96]`.
- `hs4`: the last Swin hidden state as the network uses it, `swinViT(x, normalize=True)[4]`, `[1, 768, 3, 3, 3]`.

Each metric over the 6 gate tiles pooled (every value of every tile concatenated in gate order), `x` the run's output
and `r` the fp32 output, in float64:

| row | definition | v2 type | floor |
|---|---|---|---|
| `logits_pcc` | Pearson correlation of the logits (`metrics.pcc`) | similarity | 1e-5 |
| `logits_nrmse` | rms(x - r) / std(r) of the logits (`metrics.nrmse`) | relative_error | 2e-3 |
| `hs4_pcc` | as above, hs4 | similarity | 1e-5 |
| `hs4_nrmse` | as above, hs4 | relative_error | 2e-3 |
| `label_agreement` | fraction of voxels, all tiles, whose argmax over the 14 channels equals fp32's | agreement | 1e-3 |
| `organ_dice` | mean over the 13 organ classes of the Dice of the run's and fp32's argmax masks, each organ pooled over all tiles; an organ absent from both is skipped | agreement | 1e-3 |

## 5. Gate `lung`
### 5.1 Crops
Per case, the preprocessed volume and a crop of `[128, 128, 64]` voxels (divisible by the bundle's `size_divisible`
16 x 16 x 8). The crop centre is the centroid of the case's right lung: the union of the TotalSegmentator masks
`lung_upper_lobe_right`, `lung_middle_lobe_right`, `lung_lower_lobe_right`, put through LoadImaged, EnsureChannelFirstd,
Orientationd RAS and Spacingd with the same pixdim and `mode="nearest"`, centroid in that grid rounded down; the start
is centroid - crop // 2, clipped into the volume, which is zero-padded at the end of any axis shorter than the crop
(`gate.crop_center_start`, `gate.cut`). The label grid must have the image grid's shape, or the case is not used.

| split | cases |
|---|---|
| development | TotalSegmentator `s0753` (crop at the volume centre; this case has no masks here) |
| gate | TotalSegmentator `s0735`, `s0802`, `s0829`, `s1176`: 4 crops, this order |

### 5.2 Outputs and metrics
The network's head outputs (MONAI `RetinaNet.forward`, before the detector): `cls` = classification logits per FPN level
`[1, 3, 32, 32, 32]`, `[1, 3, 16, 16, 16]`, `[1, 3, 8, 8, 8]` (3 anchors, 1 class) and `box` = box regression
`[1, 18, ...]` at the same levels. Metrics over the 4 gate crops, levels concatenated in level order, crops in gate
order:

| row | definition | v2 type | floor |
|---|---|---|---|
| `cls_logits_pcc` | Pearson correlation of all classification logits | similarity | 1e-5 |
| `cls_logits_nrmse` | rms(x - r) / std(r), classification logits | relative_error | 2e-3 |
| `box_reg_pcc` | Pearson correlation of all box-regression outputs | similarity | 1e-5 |
| `box_reg_nrmse` | rms(x - r) / std(r), box regression | relative_error | 2e-3 |
| `top100_prob_abs_err` | per crop: the 100 anchors with the highest fp32 sigmoid probability (all levels; ties by index), the mean of \|p_run - p_fp32\| there; then the mean over the crops | abs_unitless | 2e-3 |

## 6. Verdicts
Each row: GATES_V2_PREREG section 4. A row's references are the manifest entries of all its gate samples for that
output: INCONCLUSIVE if any is missing, mismatched or off the canonical environment; NO-DATA if the pooled bf16 and fp32
tensors are identical (equal sha256 over the concatenated float32 bytes). A device output that is missing for any tile
or crop, has another shape or is not finite fails its rows.

Each gate's verdict is `gates_v2.port_verdict` of its rows (6 for `swin`, 5 for `lung`). The pack's verdict is
`port_verdict` of all 11 rows. All rows are published with `d_device`, `e_ref`, the bound and the verdict.

## 7. Reference and device procedure
1. Commit this file.
2. Make the gate inputs once (`code/scripts/make_inputs.py`, WAVEFIVE CPU, MONAI 1.6.2) into the git-ignored
   `eval/cache/inputs/`, one file per tile or crop, and commit their sha256 with the sha256 of every source file (CT,
   masks) in `docs/GATES_INPUTS.md`, before any reference or device output on a gate input exists. That file adds
   hashes only.
3. `make_refs.py` (canonical environment, fp32 then bf16) from those files; commit the manifest.
4. M2: device development on development inputs and random inputs only; the profile is fixed and committed.
5. M3: one device run per gate from a clean checkout at a committed HEAD, then `score`; commit the evidence with the
   verdict as measured (`packaging/evidence/p150/wavefive-r7-9700x/m3/`).

## 8. Reported, not gated
### 8.1 Swin UNETR whole volumes
The bundle's inferer (SlidingWindowInferer, roi 96^3, sw_batch_size 4, overlap 0.5, constant blend; MONAI blends in
fp32) over each gate case's whole preprocessed volume, fp32 CPU and device: voxel label agreement and per-organ Dice of
the device's argmax against fp32's, and the window count. No bf16 reference: at about 19 min per window on this CPU a
volume of about 100 windows would take more than a day, so these are device-vs-fp32 figures without a v2 bound and are
labelled so.

### 8.2 Organ Dice against labels
TotalSegmentator `s0450` (gate case): the bundle's postprocessing (softmax, Invertd to the original grid, argmax) of the
fp32 and the device volume, Dice per BTCV organ against the case's TotalSegmentator masks (spleen, kidney_right,
kidney_left, gallbladder, esophagus, liver, stomach, aorta, inferior_vena_cava, portal_vein_and_splenic_vein, pancreas,
adrenal_gland_right, adrenal_gland_left; label definitions differ from BTCV's, so this is an indication, not the
bundle's metric), next to the bundle's own `mean_dice` 0.82. The reader change of section 2 applies.

### 8.3 Detector outputs on the gate crops
The bundle's RetinaNetDetector settings (score 0.02, top 1000 per level, NMS 0.22, 300 per image) on each run's head
outputs for each gate crop: box count, the top-10 boxes and scores, and how many fp32 boxes with score >= 0.5 have a
device box of IoU >= 0.5. Not LUNA16 FROC: no LUNA16 data and no nodule labels here.

### 8.4 M1 stage tables
Every stage of the device forward against the matching MONAI module output (fp32 CPU) on a development tile or crop,
PCC, NRMSE and max error per stage.

### 8.5 Speed (never gated; docs/WORKLOADS.md)
On WAVEFIVE, the gated profile, device and CPU in the same process, alternating, after warm-up: `swin` one 96^3 tile
(device forward alone, synchronized; host fp32 in to host fp32 logits out) and one whole volume (`spleen_7`); `lung` one
gate crop and one `[512, 512, 192]` window (the bundle's `infer_patch_size`). CPU fp32: MONAI's module with the torch
defaults of the test PC and in the canonical environment, each labelled. The PC is shared: the load average is recorded
with every timing. Computed values (multiply-add counts, rates) are labelled computed and show their arithmetic.

## 9. What these gates do not show
They compare the device with the CPU on the same input. They do not show the bundles' accuracy (no BTCV or LUNA16 data
here), do not cover batch > 1, and say nothing about clinical use.

## 10. Constants (machine-readable; `code/tt_monai_pack/tests/test_gate_host.py` compares them with the code)
```json
{
  "K": 1.5,
  "floors": {"similarity": 1e-05, "agreement": 0.001, "relative_error": 0.002, "abs_unitless": 0.002},
  "swin": {
    "rows": ["logits_pcc", "logits_nrmse", "hs4_pcc", "hs4_nrmse", "label_agreement", "organ_dice"],
    "roi": [96, 96, 96],
    "tile_offset_b": [24, -24, 24],
    "cases": {"dev": ["msd:spleen_2", "totalseg:s0235"], "gate": ["msd:spleen_7", "msd:spleen_11", "totalseg:s0450"]},
    "organs": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
  },
  "lung": {
    "rows": ["cls_logits_pcc", "cls_logits_nrmse", "box_reg_pcc", "box_reg_nrmse", "top100_prob_abs_err"],
    "crop": [128, 128, 64],
    "topk": 100,
    "cases": {"dev": ["totalseg:s0753"], "gate": ["totalseg:s0735", "totalseg:s0802", "totalseg:s0829", "totalseg:s1176"]},
    "crop_center": ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
  }
}
```

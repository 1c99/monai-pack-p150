# Workloads

Computed, not measured: multiply-adds of the MONAI modules (Conv3d, ConvTranspose3d, Linear: output elements x input
channels x kernel taps), counted with forward hooks on the bundles' networks (2026-12-25), plus the attention matmuls
of the Swin blocks (2 x windows x heads x n^2 x 16 per block). The card's stored layout pads channels to 32 and does
more multiply-adds than these.

| workload | shape | multiply-adds |
|---|---|---|
| Swin UNETR tile (the bundle's roi) | `[1, 1, 96, 96, 96]` | 307.1 G (convs + linears) + 11.4 G (attention) |
| of which decoder1 / encoder1 (96^3 level) | | 171.2 G / 56.2 G |
| of which the four Swin stages (linears) | | 12.9 G |
| Swin UNETR volume | sliding window, roi 96^3, overlap 0.5 | windows x tile |
| RetinaNet gate crop | `[1, 1, 128, 128, 64]` | 633.1 G (backbone + FPN 98.6 G, classification head 265.3 G, regression head 269.2 G) |
| RetinaNet bundle window | `[1, 1, 512, 512, 192]` | about 48 x the crop (computed from the voxel ratio; the heads dominate) |

CPU reference cost: a development probe (random input, one Swin UNETR tile in fp32 and bf16, the test PC, canonical
environment, under load, 2026-12-25). Its timings are kept in the development record. Device and CPU speed are measured
in M3 (docs/GATES.md section 8.5).

# MONAI op -> card op map

Activations live channels-last in DRAM. Conv paths keep `[1, D, H, W, C']` bf16 row-major tensors (tt-med-common's
UNet engine, vendored from tt-med-common 0.6.0 @ 1defb18); token paths keep `[N, C']` rows in TILE layout. `C'` is
the channel count rounded up to 32, with the real channels at fixed stored positions and every padded channel exactly
zero (zero weights, zero bias, zero gamma and beta). The host plans (`swin_plan.py`, `retina_plan.py`) hold every
weight in that stored layout and `run_torch` executes the same steps in torch; host tests prove each plan against
MONAI's own forward (float64 and float32).

## Swin UNETR
| MONAI | card | notes |
|---|---|---|
| input `[1, 1, 96^3]` | one bf16 upload of the real channel; zero-padded to 32 channels and permuted to channels-last on the card (`tile_io.upload`) | data movement |
| PatchEmbed Conv3d k2 s2 + bias | `ttnn.experimental.conv3d` | |
| LayerNorm (blocks, merging, proj_out) | composite: `ttnn.sum` / multiply by 1/c / masked centering / `ttnn.rsqrt` / affine, fp32 | masks the padded channels of stage 1 (48 of 64) and of its merging (384 of 512) |
| F.pad to whole windows, torch.roll, window_partition | one row gather (`ttnn.embedding`) per block from a precomputed index table; index N = a zero row | tables made by running MONAI's own functions on row numbers |
| window_reverse, roll back, crop | one row gather per block | |
| qkv Linear (q scaled by hd^-0.5 = 0.25, folded, exact) | `ttnn.linear`, heads stored as 32 columns (16 real) | |
| qkv split into heads | `ttnn.transformer.split_query_key_value_and_split_heads` (k transposed) | |
| q k^T + relative position bias (+ shift mask) | batched `ttnn.matmul` (windows x heads), fp32 out, `ttnn.add` of the fp32 bias tensor | padded key slots get -1e9; no SDPA op (small q chunks give wrong values from batch 4 at 18b718f8) |
| softmax | `ttnn.softmax`, fp32 | |
| attn @ v, head concat, proj Linear | `ttnn.matmul`, `ttnn.transformer.concatenate_heads`, `ttnn.linear` | |
| residual adds | `ttnn.add`, fp32 residual stream | |
| MLP Linear, GELU (exact), Linear | `ttnn.linear`, `ttnn.gelu` | |
| PatchMerging slices + cat | one row gather to `[N/8, 8 C']` | |
| UnetResBlock convs (no bias) | `ttnn.experimental.conv3d` | the engine's blocking rules (`unet/blocking.py`) |
| InstanceNorm3d (no affine) + residual + LeakyReLU | tt-med-common fused norm (`fused_norm.py`, fp32 statistics) | gamma 1, beta 0 |
| ConvTranspose3d k2 s2 | 1x1 conv3d to 8 x C' channels in (kd, kh, kw, c) order + depth-to-space (`ttnn.permute`) | exact rearrangement |
| torch.cat (skip) | `ttnn.concat` on channels | the halves keep their stored positions |
| out Conv3d 1x1 + bias | `ttnn.experimental.conv3d` | |
| logits | download, host drops padded channels | data movement |

## RetinaNet
| MONAI | card | notes |
|---|---|---|
| input `[1, 1, X, Y, Z]` | host: the 7 shifts of the single channel along the last axis as channels 0..6 (exact im2col of one kernel axis, `retina_plan.fold_input`); upload pads to 32 channels on the card | lets the 7x7x7 stem run as a 7x7x1 conv3d: a 343-tap kernel exceeds the conv3d weight block of the L1 |
| conv1 + bn1 (folded, float64) + ReLU | `conv3d` k(7,7,1) s(2,2,1), `ttnn.relu` | |
| MaxPool3d k3 s2 p1 | separable max (exact): up to 64 MiB of input `ttnn.max_pool2d` over the two inner axes (outer axis as batch), then 3 x 1 over the outer axis; above, per axis a zero pad, three strided `ttnn.slice` and two `ttnn.maximum` | zero padding equals -inf padding after ReLU; both paths checked bit for bit on the card (docs/M2.md) |
| Bottleneck convs + BN (folded) + ReLU, residual add | `conv3d`, `ttnn.relu`, `ttnn.add` | |
| FPN inner/layer convs | `conv3d` (bias) | |
| nearest x2 top-down | `ttnn.upsample` (nearest) 2 x 2 over the inner axes, then 2 x 1 over the outer axis | exact repetition |
| MaxPool3d k1 s2 (pool level) | strided `ttnn.slice` (step 2 on each spatial axis) | exact |
| head convs | `conv3d` | |
| GroupNorm(8, 256) + ReLU | rows `[1, 1, voxels, 256]` in fp32: per-channel sums (`ttnn.sum`, accurate fp32 path), group means by a block-averaging matmul (1/32, exact in bf16) on a bf16 hi + lo split of the channel means, second pass for the variance, rsqrt, affine, ReLU | the matmul unit reads fp32 inputs as tf32 (4e-4 relative error measured); the split avoids that |
| head outputs | download per level | |
| anchors, box decoding, NMS | host, MONAI | not part of the network |

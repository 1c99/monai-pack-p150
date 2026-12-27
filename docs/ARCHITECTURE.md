# Architecture of the two bundle networks

Both networks are MONAI classes built from the bundles' `configs/inference.json` (`network_def`), with `models/model.pt`
loaded strictly (`code/tt_monai_pack/bundle.py`). Parameter counts are those of the loaded modules.

## 1. Swin UNETR (`swin_unetr_btcv_segmentation` 0.6.0): 62,187,296 parameters
`SwinUNETR(spatial_dims=3, in_channels=1, out_channels=14, feature_size=48, use_checkpoint=False)`, MONAI 1.6.2
defaults otherwise: patch size 2, depths (2, 2, 2, 2), heads (3, 6, 12, 24), window 7, qkv bias, MLP ratio 4, exact
GELU, LayerNorm eps 1e-5, `downsample="merging"` (MONAI's `PatchMerging`, slice order x0..x7 as in its code),
`use_v2=False`, `normalize=True`, no patch norm, no dropout, no flash attention (the explicit softmax path).

Shapes for one 96^3 tile (`[B, C, D, H, W]`; the Swin blocks work channels-last on `[B, D, H, W, C]`):

| part | grid | channels | detail |
|---|---|---|---|
| patch_embed | 48^3 | 48 | Conv3d k2 s2, bias |
| hs0 = LN(patch_embed) | 48^3 | 48 | LayerNorm without affine over channels |
| layers1: 2 blocks | 48^3 (padded to 49^3) | 48 | window 7^3 = 343 tokens, 343 windows, 3 heads of 16; block 2 shifted by 3 with the -100 mask |
| PatchMerging -> hs1 | 24^3 | 96 | 8 strided slices, LayerNorm(384), Linear 384 -> 96 no bias |
| layers2 | 24^3 (28^3) | 96 | 64 windows, 6 heads |
| PatchMerging -> hs2 | 12^3 | 192 | |
| layers3 | 12^3 (14^3) | 192 | 8 windows, 12 heads |
| PatchMerging -> hs3 | 6^3 | 384 | |
| layers4 | 6^3 | 384 | the window shrinks to the grid: 6^3 = 216 tokens, 1 window, no shift, 24 heads; MONAI indexes the 7^3 relative position table with `index[:216, :216]` |
| PatchMerging -> hs4 | 3^3 | 768 | |
| encoder1 (x) | 96^3 | 1 -> 48 | UnetResBlock: conv3 -> IN -> LReLU -> conv3 -> IN, + IN(conv1x1(x)), LReLU |
| encoder2 (hs0), encoder3 (hs1), encoder4 (hs2), encoder10 (hs4) | 48^3, 24^3, 12^3, 3^3 | 48, 96, 192, 768 | UnetResBlock with identity residual |
| decoder5 (encoder10, hs3) ... decoder1 (decoder2, encoder1) | 6^3 ... 96^3 | 768 -> 384 ... 48 -> 48 | ConvTranspose3d k2 s2 (no bias), concat with the skip, UnetResBlock with a 1x1 residual conv |
| out | 96^3 | 48 -> 14 | Conv3d 1x1 with bias |

Convolutions in the UNETR blocks have no bias; InstanceNorm3d has no affine (eps 1e-5); LeakyReLU slope 0.01.

## 2. RetinaNet (`lung_nodule_ct_detection` 0.6.11): 20,902,741 parameters
`RetinaNet(spatial_dims=3, num_classes=1, num_anchors=3, feature_extractor=resnet_fpn_feature_extractor(resnet50(
spatial_dims=3, n_input_channels=1, conv1_t_stride=[2,2,1], conv1_t_size=[7,7,7]), 3, False, [1, 2], None),
size_divisible=[16,16,8], use_list_output=False)`.

Shapes for one `[128, 128, 64]` gate crop:

| part | grid | channels | detail |
|---|---|---|---|
| conv1 + bn1 + ReLU | 64 x 64 x 64 | 1 -> 64 | Conv3d k7 s(2,2,1) p3, no bias |
| maxpool | 32^3 | 64 | MaxPool3d k3 s2 p1 |
| layer1: 3 bottlenecks | 32^3 | 256 | 1x1 -> 3x3x3 -> 1x1 with BatchNorm (eval), ReLU; block 1 has a 1x1 downsample conv (with bias) + BN |
| layer2: 4 bottlenecks | 16^3 | 512 | block 1 strides 2 in its 3x3x3 conv and its 1x1 downsample |
| FPN | 32^3, 16^3 | 256 | 1x1 inner convs, nearest x2 top-down, 3x3x3 layer convs (all with bias) |
| FPN pool level | 8^3 | 256 | MaxPool3d k1 s2 of the 16^3 level (a stride-2 subsample) |
| classification head (shared over levels) | each level | 256 -> 3 | 4 x (Conv3d 3x3x3 + GroupNorm(8, 256) + ReLU), Conv3d 3x3x3 -> 3 anchors x 1 class |
| regression head | each level | 256 -> 18 | the same tower, Conv3d 3x3x3 -> 3 anchors x 6 box deltas |

ResNet layers 3 and 4 are built by MONAI but not executed (the extractor returns layers 1 and 2) and not in the
checkpoint's use. The detector (`RetinaNetDetector`: anchors `AnchorGeneratorWithAnchorShape` with feature-map scales
1, 2, 4 and base shapes (6, 8, 4), (8, 6, 5), (10, 10, 6); box decoding; score 0.02; top 1000 per level; NMS 0.22; 300
per image; sliding window 512 x 512 x 192 with overlap 0.25 for larger images) runs on the host in MONAI's code.

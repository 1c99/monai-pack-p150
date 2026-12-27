"""MONAI RetinaNet (the lung_nodule_ct_detection bundle's network_def) as the host-side plan of the device port.

`plan_retinanet(net)` reads the MONAI module once and returns a `RetinaPlan`: every conv3d weight in the layout the card
uses, BatchNorm folded in (float64), GroupNorm parameters. `run_torch(plan, x)` executes the plan in torch with the
steps of the device (`tt/retina.py`); the host test proves the decomposition against MONAI's own forward.

Steps that differ from MONAI's module code (all exact in real arithmetic):
- Stem fold. conv1 is 7x7x7 with stride (2, 2, 1): the 343-tap kernel exceeds the conv3d weight block of the L1
  (blocking.MAX_WEIGHT_TILES). The host (data movement only) writes the 7 shifts of the single input channel along the
  last spatial axis (stride 1 there) as channels 0..6 (`fold_input`, zero outside the volume as conv1's padding), and
  the card runs a 7x7x1 conv3d with stride (2, 2, 1) on them: w'[o, s, a, b, 0] = w[o, 0, a, b, s].
- BatchNorm (eval) folded into the preceding conv: w * g / sqrt(v + eps), (b - m) * g / sqrt(v + eps) + beta, in float64.
- MaxPool3d k3 s2 p1 after ReLU: separable (max along each axis in turn); zero padding equals -inf padding because the
  input is >= 0 and every window holds a real voxel.
- FPN nearest x2 top-down (F.interpolate to twice the size): repeat each voxel twice along each axis.
- LastLevelMaxPool (MaxPool3d k1 s2): every second voxel along each axis.
- GroupNorm(8, 256): per-channel means over the voxels, group means as the average of each group's 32 channel means
  (all groups have the same voxel count, so this is the group mean), centred values, the same for the variance
  (biased, as torch), then gamma and beta.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

Vec3 = Tuple[int, int, int]
ALIGN = 32
FOLD = 7          # stem kernel extent along the folded (last) axis
GN_EPS = 1e-5


@dataclass
class ConvW:
    """One conv3d: weight [Cout, Cin, kd, kh, kw] (float64 on the plan), bias [Cout] or None."""
    weight: torch.Tensor
    bias: Optional[torch.Tensor]
    stride: Vec3 = (1, 1, 1)
    padding: Vec3 = (0, 0, 0)


@dataclass
class Bottleneck:
    c1: ConvW
    c2: ConvW
    c3: ConvW
    down: Optional[ConvW]


@dataclass
class GN:
    groups: int
    gamma: torch.Tensor
    beta: torch.Tensor
    eps: float


@dataclass
class Head:
    convs: List[ConvW]
    norms: List[GN]
    out: ConvW


@dataclass
class RetinaPlan:
    stem: ConvW                  # conv1 + bn1 on the folded input, ReLU after
    layer1: List[Bottleneck]
    layer2: List[Bottleneck]
    inner: List[ConvW]           # FPN 1x1 lateral convs, level 0 (layer1) and 1 (layer2)
    layer: List[ConvW]           # FPN 3x3 output convs
    cls: Head
    box: Head
    cls_channels: int
    box_channels: int
    fold_pad: int                # zero padding of the folded axis (conv1's padding there)


def _bn_fold(conv: nn.Conv3d, bn: nn.BatchNorm3d) -> Tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight.detach().double()
    b = torch.zeros(w.shape[0], dtype=torch.float64) if conv.bias is None else conv.bias.detach().double()
    scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
    return w * scale.view(-1, 1, 1, 1, 1), (b - bn.running_mean.detach().double()) * scale + bn.bias.detach().double()


def _convbn(conv: nn.Conv3d, bn: nn.BatchNorm3d) -> ConvW:
    w, b = _bn_fold(conv, bn)
    return ConvW(w, b, tuple(conv.stride), tuple(conv.padding))


def _conv(conv: nn.Conv3d) -> ConvW:
    return ConvW(conv.weight.detach().double(), None if conv.bias is None else conv.bias.detach().double(),
                 tuple(conv.stride), tuple(conv.padding))


def _bottleneck(m: nn.Module) -> Bottleneck:
    down = None if m.downsample is None else _convbn(m.downsample[0], m.downsample[1])
    return Bottleneck(_convbn(m.conv1, m.bn1), _convbn(m.conv2, m.bn2), _convbn(m.conv3, m.bn3), down)


def _head(m: nn.Module, out: nn.Conv3d) -> Head:
    convs, norms = [], []
    for layer in m.conv:
        if isinstance(layer, nn.Conv3d):
            convs.append(_conv(layer))
        elif isinstance(layer, nn.GroupNorm):
            norms.append(GN(layer.num_groups, layer.weight.detach().double(), layer.bias.detach().double(), layer.eps))
        else:
            assert isinstance(layer, nn.ReLU), layer
    assert len(convs) == len(norms) == 4
    return Head(convs, norms, _conv(out))


def plan_retinanet(net: nn.Module) -> RetinaPlan:
    body, fpn = net.feature_extractor.body, net.feature_extractor.fpn
    c1 = body.conv1
    k, s, p = tuple(c1.kernel_size), tuple(c1.stride), tuple(c1.padding)
    assert k == (7, 7, 7) and s == (2, 2, 1) and c1.in_channels == 1, (k, s, c1.in_channels)
    assert isinstance(body.maxpool, nn.MaxPool3d) and body.maxpool.kernel_size == 3 and body.maxpool.stride == 2 \
        and body.maxpool.padding == 1
    assert list(dict(body.named_children())) == ["conv1", "bn1", "act", "maxpool", "layer1", "layer2"]
    w, b = _bn_fold(c1, body.bn1)
    wf = torch.zeros(w.shape[0], ALIGN, k[0], k[1], 1, dtype=torch.float64)
    wf[:, :FOLD, :, :, 0] = w[:, 0].permute(0, 3, 1, 2)          # [o, a, b, s] -> [o, s, a, b]
    stem = ConvW(wf, b, s, (p[0], p[1], 0))
    assert isinstance(fpn.extra_blocks.maxpool, nn.MaxPool3d) and fpn.extra_blocks.maxpool.kernel_size == 1 \
        and fpn.extra_blocks.maxpool.stride == 2
    return RetinaPlan(stem, [_bottleneck(m) for m in body.layer1], [_bottleneck(m) for m in body.layer2],
                      [_conv(c) for c in fpn.inner_blocks], [_conv(c) for c in fpn.layer_blocks],
                      _head(net.classification_head, net.classification_head.cls_logits),
                      _head(net.regression_head, net.regression_head.bbox_reg),
                      net.classification_head.cls_logits.out_channels, net.regression_head.bbox_reg.out_channels,
                      p[2])


# ---- torch executor: the device steps, channels-last [1, D, H, W, C] ----

def fold_input(x: torch.Tensor, pad: int = 3) -> torch.Tensor:
    """[1, 1, X, Y, Z] -> [1, 7, X, Y, Z]: channel s = the input shifted by s - pad along Z, zero outside."""
    assert x.shape[:2] == (1, 1), x.shape
    xp = F.pad(x, (pad, pad))
    z = x.shape[-1]
    return torch.cat([xp[..., s:s + z] for s in range(FOLD)], dim=1)


def conv(x: torch.Tensor, cw: ConvW) -> torch.Tensor:
    w = cw.weight.to(x.dtype)
    if w.shape[1] > x.shape[-1]:
        w = w[:, :x.shape[-1]]
    y = F.conv3d(x.permute(0, 4, 1, 2, 3), w, None if cw.bias is None else cw.bias.to(x.dtype), cw.stride,
                 cw.padding)
    return y.permute(0, 2, 3, 4, 1)


def maxpool_k3s2p1(x: torch.Tensor) -> torch.Tensor:
    """Separable max over each spatial axis of [1, D, H, W, C]: window 3, stride 2, zero padding 1 (x >= 0)."""
    for axis in (1, 2, 3):
        out = (x.shape[axis] - 1) // 2 + 1
        xp = F.pad(x, [0, 0] * (x.ndim - 1 - axis) + [1, 1])
        parts = [xp.narrow(axis, s, 2 * out - 1)[(slice(None),) * axis + (slice(None, None, 2),)] for s in range(3)]
        x = torch.maximum(torch.maximum(parts[0], parts[1]), parts[2])
    return x


def upsample2(x: torch.Tensor) -> torch.Tensor:
    for axis in (1, 2, 3):
        x = x.repeat_interleave(2, dim=axis)
    return x


def subsample2(x: torch.Tensor) -> torch.Tensor:
    return x[:, ::2, ::2, ::2]


def group_norm_relu(x: torch.Tensor, gn: GN) -> torch.Tensor:
    c = x.shape[-1]
    g = c // gn.groups
    rows = x.reshape(-1, c)
    mean = rows.mean(0).reshape(gn.groups, g).mean(1).repeat_interleave(g)
    xc = rows - mean
    var = (xc * xc).mean(0).reshape(gn.groups, g).mean(1).repeat_interleave(g)
    y = xc * torch.rsqrt(var + gn.eps) * gn.gamma.to(x.dtype) + gn.beta.to(x.dtype)
    return torch.relu(y).reshape(x.shape)


def bottleneck(x: torch.Tensor, bn: Bottleneck) -> torch.Tensor:
    h = torch.relu(conv(x, bn.c1))
    h = torch.relu(conv(h, bn.c2))
    h = conv(h, bn.c3)
    r = x if bn.down is None else conv(x, bn.down)
    return torch.relu(h + r)


def head(x: torch.Tensor, hd: Head) -> torch.Tensor:
    for cw, gn in zip(hd.convs, hd.norms):
        x = group_norm_relu(conv(x, cw), gn)
    return conv(x, hd.out)


def _ncdhw(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 4, 1, 2, 3)


def run_torch(plan: RetinaPlan, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """x [1, 1, X, Y, Z] -> every stage output in MONAI's layout [1, C, ...] (stem, pool, layer1, layer2, fpn0..2,
    cls0..2, box0..2)."""
    out = {}
    h = fold_input(x, plan.fold_pad).permute(0, 2, 3, 4, 1)
    h = torch.relu(conv(h, plan.stem))
    out["stem"] = h
    h = maxpool_k3s2p1(h)
    out["pool"] = h
    for b in plan.layer1:
        h = bottleneck(h, b)
    out["layer1"] = c2 = h
    for b in plan.layer2:
        h = bottleneck(h, b)
    out["layer2"] = c3 = h
    inner3 = conv(c3, plan.inner[1])
    p3 = conv(inner3, plan.layer[1])
    inner2 = conv(c2, plan.inner[0]) + upsample2(inner3)
    p2 = conv(inner2, plan.layer[0])
    feats = [p2, p3, subsample2(p3)]
    for i, f in enumerate(feats):
        out[f"fpn{i}"] = f
    for i, f in enumerate(feats):
        out[f"cls{i}"] = head(f, plan.cls)
        out[f"box{i}"] = head(f, plan.box)
    return {k: _ncdhw(v).contiguous() for k, v in out.items()}


def monai_stages(net: nn.Module, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """MONAI's own forward with the stage names of run_torch."""
    body = net.feature_extractor.body
    out = {}
    with torch.inference_mode():
        h = body.act(body.bn1(body.conv1(x)))
        out["stem"] = h
        h = body.maxpool(h)
        out["pool"] = h
        out["layer1"] = body.layer1(h)
        out["layer2"] = body.layer2(out["layer1"])
        feats = list(net.feature_extractor.fpn({"0": out["layer1"], "1": out["layer2"]}).values())
        for i, f in enumerate(feats):
            out[f"fpn{i}"] = f
        cls = net.classification_head(feats)
        box = net.regression_head(feats)
        for i in range(len(feats)):
            out[f"cls{i}"] = cls[i]
            out[f"box{i}"] = box[i]
    return out


def network_outputs(net: nn.Module, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
    with torch.inference_mode():
        y = net(x)
    return {"cls": list(y[net.cls_key]), "box": list(y[net.box_reg_key])}


def levels(stages: Dict[str, torch.Tensor], n: int = 3) -> Dict[str, List[torch.Tensor]]:
    return {"cls": [stages[f"cls{i}"] for i in range(n)], "box": [stages[f"box{i}"] for i in range(n)]}


def output_shapes(crop: Sequence[int]) -> List[Vec3]:
    """Level shapes of the head outputs for a crop: stem /2 in-plane, pool /2, layer2 /2, pool level /2."""
    a, b, c = crop
    l0 = (a // 4, b // 4, c // 2)
    return [l0, tuple(v // 2 for v in l0), tuple(v // 4 for v in l0)]

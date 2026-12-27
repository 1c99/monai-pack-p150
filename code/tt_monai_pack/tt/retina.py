"""MONAI 3D RetinaNet (lung nodule detector) on the p150: `TtRetinaNet(plan, device, profile)` runs a
`retina_plan.RetinaPlan` step for step on channels-last [1, D, H, W, C] bf16 row-major tensors.

- conv3d: tt-med-common's ops.Conv (BatchNorm folded on the host, float64, then bf16 weights).
- ReLU, residual add, maximum, strided slice, pad: ttnn eltwise / data movement ops on the row-major tensors.
- MaxPool3d k3 s2 p1: separable max (exact). Up to 64 MiB of input (the 128 x 128 x 64 crops: 32 MiB) ttnn.max_pool2d
  over the two inner axes with the outer axis as batch, then over the outer axis (3 x 1); above that, pad + strided
  slices + ttnn.maximum per axis, DRAM interleaved (ttnn.max_pool2d holds its height-sharded input in L1; the stem
  output of a 512 x 512 x 192 window is 1.6 GB). On the development crop: 63 vs 87 ms per forward.
- FPN nearest x2: ttnn.upsample over the two inner axes, then over the outer axis (scale 2 x 1).
- LastLevelMaxPool (k1 s2): strided slice.
- GroupNorm(8, 256) + ReLU: tile rows [1, 1, voxels, 256]; per-channel sums over the rows in fp32 (the accurate fp32
  reduce), group means by a block-averaging matmul (1/32 per group, exact in bf16) applied to a bf16 hi + lo split of
  the fp32 channel means (the matmul unit reads fp32 inputs as tf32: 4e-4 relative error measured, the split brings it
  to ~1e-5); centred values, the same for the variance, rsqrt, gamma, beta, ReLU in fp32; bf16 out.

The host does data movement only: the stem fold (`retina_plan.fold_input`), the upload (tile_io.upload pads the
channels on the device) and the read-back of the six head outputs (tile_io.download).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

import torch
import ttnn

from .._vendor.tt_med_common.unet import ops, tile_io
from .._vendor.tt_med_common.unet.profiles import Profile as UNetProfile
from .. import retina_plan as rp

DRAM = ttnn.DRAM_MEMORY_CONFIG


@dataclass(frozen=True)
class Profile:
    name: str
    conv_fidelity: str
    gn_dtype: str             # GroupNorm statistics and normalisation


PROFILES = {
    "accurate": Profile("accurate", "HiFi4", "float32"),
    "fast": Profile("fast", "HiFi2", "float32"),
}
DEFAULT_PROFILE = "accurate"
DT = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16}


def _kcfg(device, fidelity: str):
    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=getattr(ttnn.MathFidelity, fidelity),
                                                  math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)


def _pad_out(cw: rp.ConvW) -> rp.ConvW:
    """Output channels padded to a multiple of 32 with zero rows (the head outputs: 3 and 18)."""
    c = cw.weight.shape[0]
    p = ops.pad_to(c) - c
    if not p:
        return cw
    w = torch.cat([cw.weight, cw.weight.new_zeros((p, *cw.weight.shape[1:]))])
    b = None if cw.bias is None else torch.cat([cw.bias, cw.bias.new_zeros(p)])
    return rp.ConvW(w, b, cw.stride, cw.padding)


def _free(*ts):
    for t in ts:
        ttnn.deallocate(t)


class _Conv:
    def __init__(self, cw: rp.ConvW, device, prof: Profile, uprof: UNetProfile, relu: bool = False):
        self.op = ops.Conv(device, cw.weight.float(), None if cw.bias is None else cw.bias.float(), cw.stride,
                           cw.padding, prof.conv_fidelity, uprof)
        self.relu = relu

    def __call__(self, x):
        y = self.op(x)
        if not self.relu:
            return y
        out = ttnn.relu(y, memory_config=DRAM)
        ttnn.deallocate(y)
        return out


class _Bottleneck:
    def __init__(self, b: rp.Bottleneck, device, prof, uprof):
        self.c1 = _Conv(b.c1, device, prof, uprof, relu=True)
        self.c2 = _Conv(b.c2, device, prof, uprof, relu=True)
        self.c3 = _Conv(b.c3, device, prof, uprof)
        self.down = None if b.down is None else _Conv(b.down, device, prof, uprof)

    def __call__(self, x):
        h1 = self.c1(x)
        h2 = self.c2(h1)
        ttnn.deallocate(h1)
        h3 = self.c3(h2)
        ttnn.deallocate(h2)
        r = x if self.down is None else self.down(x)
        s = ttnn.add(h3, r, memory_config=DRAM)
        ttnn.deallocate(h3)
        if r is not x:
            ttnn.deallocate(r)
        out = ttnn.relu(s, memory_config=DRAM)
        ttnn.deallocate(s)
        return out


class _GroupNormReLU:
    def __init__(self, gn: rp.GN, channels: int, device, prof: Profile):
        self.dt = DT[prof.gn_dtype]
        self.eps = gn.eps
        self.k = _kcfg(device, "HiFi4")
        g = channels // gn.groups
        avg = torch.kron(torch.eye(gn.groups), torch.full((g, g), 1.0 / g))
        self.avg = ttnn.from_torch(avg, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM)
        self.gamma = ttnn.from_torch(gn.gamma.float().reshape(1, 1, 1, -1), dtype=self.dt, layout=ttnn.TILE_LAYOUT,
                                     device=device, memory_config=DRAM)
        self.beta = ttnn.from_torch(gn.beta.float().reshape(1, 1, 1, -1), dtype=self.dt, layout=ttnn.TILE_LAYOUT,
                                    device=device, memory_config=DRAM)

    def _group_mean(self, col_sum, n: int):
        """[1, 1, 1, C] per-channel sums -> per-channel group means (fp32)."""
        m = ttnn.multiply(col_sum, 1.0 / n)
        hi = ttnn.typecast(m, ttnn.bfloat16)
        rest = ttnn.subtract(m, ttnn.typecast(hi, ttnn.float32))
        lo = ttnn.typecast(rest, ttnn.bfloat16)
        a = ttnn.matmul(hi, self.avg, dtype=ttnn.float32, compute_kernel_config=self.k)
        b = ttnn.matmul(lo, self.avg, dtype=ttnn.float32, compute_kernel_config=self.k)
        out = ttnn.add(a, b)
        _free(m, hi, rest, lo, a, b)
        return out

    def __call__(self, y):
        n, d, h, w, c = y.shape
        rows = d * h * w
        t = ttnn.to_layout(ttnn.reshape(y, (1, 1, rows, c)), ttnn.TILE_LAYOUT, memory_config=DRAM)
        x = ttnn.typecast(t, self.dt)
        ttnn.deallocate(t)
        s1 = ttnn.sum(x, dim=-2, keepdim=True, compute_kernel_config=self.k)
        mean = self._group_mean(s1, rows)
        xc = ttnn.subtract(x, mean, memory_config=DRAM)
        _free(x, s1, mean)
        sq = ttnn.multiply(xc, xc, memory_config=DRAM)
        s2 = ttnn.sum(sq, dim=-2, keepdim=True, compute_kernel_config=self.k)
        ttnn.deallocate(sq)
        var = self._group_mean(s2, rows)
        scale = ttnn.multiply(ttnn.rsqrt(ttnn.add(var, self.eps)), self.gamma)
        _free(s2, var)
        z = ttnn.add(ttnn.multiply(xc, scale, memory_config=DRAM), self.beta, memory_config=DRAM)
        _free(xc, scale)
        zr = ttnn.relu(z, memory_config=DRAM)
        ttnn.deallocate(z)
        zb = ttnn.typecast(zr, ttnn.bfloat16) if zr.dtype != ttnn.bfloat16 else zr
        if zb is not zr:
            ttnn.deallocate(zr)
        out = ttnn.to_layout(zb, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(zb)
        return ttnn.reshape(out, (n, d, h, w, c))


class _Head:
    def __init__(self, hd: rp.Head, device, prof, uprof):
        self.convs = [_Conv(cw, device, prof, uprof) for cw in hd.convs]
        self.norms = [_GroupNormReLU(gn, cw.weight.shape[0], device, prof) for gn, cw in zip(hd.norms, hd.convs)]
        self.out = _Conv(_pad_out(hd.out), device, prof, uprof)

    def __call__(self, x):
        h = x
        for conv, norm in zip(self.convs, self.norms):
            y = conv(h)
            if h is not x:
                ttnn.deallocate(h)
            h = norm(y)
            ttnn.deallocate(y)
        out = self.out(h)
        ttnn.deallocate(h)
        return out


POOL2D_MAX_BYTES = 64 << 20   # max_pool2d path up to this input size (the crops: 32 MiB), strided slices above


def maxpool_k3s2p1(x):
    """[1, D, H, W, C] row-major bf16 (>= 0) -> [1, D/2, H/2, W/2, C]. Both paths are exact (a max): ttnn.max_pool2d
    when the input fits POOL2D_MAX_BYTES, else maxpool_strided."""
    n, d, h, w, c = x.shape
    return maxpool_pool2d(x) if d * h * w * c * 2 <= POOL2D_MAX_BYTES else maxpool_strided(x)


def maxpool_pool2d(x):
    """ttnn.max_pool2d over the two inner axes with the outer axis as batch, then over the outer axis (3 x 1)."""
    n, d, h, w, c = x.shape
    a = ttnn.max_pool2d(ttnn.reshape(x, (1, 1, d * h * w, c)), d, h, w, c, [3, 3], [2, 2], [1, 1], [1, 1],
                        applied_shard_scheme=ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
    h2, w2 = (h - 1) // 2 + 1, (w - 1) // 2 + 1
    a_d = ttnn.to_memory_config(a, DRAM)
    ttnn.deallocate(a)
    b = ttnn.max_pool2d(a_d, 1, d, h2 * w2, c, [3, 1], [2, 1], [1, 0], [1, 1],
                        applied_shard_scheme=ttnn.TensorMemoryLayout.HEIGHT_SHARDED)
    ttnn.deallocate(a_d)
    out = ttnn.to_memory_config(b, DRAM)
    ttnn.deallocate(b)
    return ttnn.reshape(out, (n, (d - 1) // 2 + 1, h2, w2, c))


def maxpool_strided(x):
    """Separable max along D, H, W, each as a zero pad of one voxel, three strided slices (start 0, 1, 2, step 2) and
    two maxima; DRAM interleaved at any size."""
    for axis in (1, 2, 3):
        n = x.shape[axis]
        out = (n - 1) // 2 + 1
        pad = [(0, 0)] * 5
        pad[axis] = (1, 1)
        xp = ttnn.pad(x, pad, 0.0)
        parts = []
        for s in range(3):
            begin, end, step = [0] * 5, list(xp.shape), [1] * 5
            begin[axis], end[axis], step[axis] = s, s + 2 * out - 1, 2
            parts.append(ttnn.slice(xp, begin, end, step, memory_config=DRAM))
        ttnn.deallocate(xp)
        m = ttnn.maximum(parts[0], parts[1], memory_config=DRAM)
        y = ttnn.maximum(m, parts[2], memory_config=DRAM)
        _free(m, *parts)
        if axis > 1:
            ttnn.deallocate(x)
        x = y
    return x


def upsample2(x):
    n, d, h, w, c = x.shape
    a = ttnn.upsample(ttnn.reshape(x, (d, h, w, c)), [2, 2], memory_config=DRAM)
    b = ttnn.upsample(ttnn.reshape(a, (1, d, 4 * h * w, c)), [2, 1], memory_config=DRAM)
    ttnn.deallocate(a)
    return ttnn.reshape(b, (n, 2 * d, 2 * h, 2 * w, c))


def subsample2(x):
    n, d, h, w, c = x.shape
    return ttnn.slice(x, [0, 0, 0, 0, 0], [n, d, h, w, c], [1, 2, 2, 2, 1], memory_config=DRAM)


STAGES = ["stem", "pool", "layer1", "layer2", "fpn0", "fpn1", "fpn2", "cls0", "cls1", "cls2", "box0", "box1", "box2"]


class TtRetinaNet:
    def __init__(self, plan: rp.RetinaPlan, device, profile: str = DEFAULT_PROFILE):
        self.plan, self.device = plan, device
        self.prof = p = PROFILES[profile] if isinstance(profile, str) else profile
        uprof = UNetProfile(p.name, conv_fidelity=p.conv_fidelity, upsample_fidelity=p.conv_fidelity,
                            head_fidelity=p.conv_fidelity, fp32_dest_acc=True, norm_dtype="float32",
                            norm_fidelity="HiFi4", fused_norm=True)
        self.stem = _Conv(plan.stem, device, p, uprof, relu=True)
        self.layer1 = [_Bottleneck(b, device, p, uprof) for b in plan.layer1]
        self.layer2 = [_Bottleneck(b, device, p, uprof) for b in plan.layer2]
        self.inner = [_Conv(c, device, p, uprof) for c in plan.inner]
        self.layer = [_Conv(c, device, p, uprof) for c in plan.layer]
        self.cls = _Head(plan.cls, device, p, uprof)
        self.box = _Head(plan.box, device, p, uprof)
        self.stage_seconds: Dict[str, float] = {}

    def upload(self, x: torch.Tensor):
        """Host fp32 [1, 1, X, Y, Z] -> device [1, X, Y, Z, 32] bf16: the stem fold, then tile_io.upload."""
        return tile_io.upload(rp.fold_input(x.float(), self.plan.fold_pad), self.device)

    def forward_device(self, x, keep: bool = False) -> Dict[str, object]:
        """Device outputs {'cls0'..'cls2', 'box0'..'box2'} ([1, D, H, W, 32]); with keep every stage of STAGES, each
        synchronized and timed in stage_seconds."""
        out: Dict[str, object] = {}
        self.stage_seconds = {}
        t0 = [time.perf_counter()]

        def mark(name, t):
            if keep:
                ttnn.synchronize_device(self.device)
                self.stage_seconds[name] = time.perf_counter() - t0[0]
                t0[0] = time.perf_counter()
                out[name] = t

        h = self.stem(x)
        mark("stem", h)
        p = maxpool_k3s2p1(h)
        if not keep:
            ttnn.deallocate(h)
        mark("pool", p)
        h = p
        for b in self.layer1:
            nh = b(h)
            if h is not p or not keep:
                ttnn.deallocate(h)
            h = nh
        c2 = h
        mark("layer1", c2)
        for b in self.layer2:
            nh = b(h)
            if h is not c2:
                ttnn.deallocate(h)
            h = nh
        c3 = h
        mark("layer2", c3)
        inner3 = self.inner[1](c3)
        p3 = self.layer[1](inner3)
        lat = self.inner[0](c2)
        up = upsample2(inner3)
        inner2 = ttnn.add(lat, up, memory_config=DRAM)
        _free(lat, up, inner3)
        p2 = self.layer[0](inner2)
        ttnn.deallocate(inner2)
        p4 = subsample2(p3)
        if not keep:
            _free(c2, c3)
        feats = [p2, p3, p4]
        for i, f in enumerate(feats):
            mark(f"fpn{i}", f)
        for i, f in enumerate(feats):
            out[f"cls{i}"] = self.cls(f)
            mark(f"cls{i}", out[f"cls{i}"])
            out[f"box{i}"] = self.box(f)
            mark(f"box{i}", out[f"box{i}"])
            if not keep:
                ttnn.deallocate(f)
        return out

    def download(self, res: Dict[str, object]) -> Dict[str, torch.Tensor]:
        """Device stage outputs -> host fp32 in MONAI's layout [1, C, ...] with the real channels (frees them)."""
        widths = {"cls": self.plan.cls_channels, "box": self.plan.box_channels}
        host = {}
        for name, t in res.items():
            c = widths.get(name[:3], t.shape[-1])
            host[name] = tile_io.download(t, c)
            ttnn.deallocate(t)
        return host

    def __call__(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        """Host fp32 [1, 1, X, Y, Z] -> {'cls': [3 levels], 'box': [3 levels]} host fp32, MONAI's layout."""
        xd = self.upload(x)
        try:
            res = self.forward_device(xd)
        finally:
            ttnn.deallocate(xd)
        return rp.levels(self.download(res))

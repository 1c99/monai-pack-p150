"""SwinUNETR on the p150: `TtSwinUNETR(plan, device, profile)` executes a `swin_plan.SwinPlan` step for step.

Token path (the Swin encoder): rows [1, 1, N, width] in TILE layout, residual stream in the profile's dtype (fp32 on
`accurate`); every rearrangement (window partition with padding and shift, window reverse, patch merging) is one
`ttnn.embedding` row gather from a precomputed uint32 index table, from a row-major bf16 copy with one appended zero
row. Attention per window and head as batched matmuls with an fp32 additive bias tensor (relative position bias and
shift mask, -1e9 on padded key slots) and a softmax.

Conv path (the UNETR encoders and decoders): tt-med-common's UNet engine ops on channels-last [1, D, H, W, C'] bf16
row-major tensors: ops.Conv (conv3d), ops.InstanceNormAct (fused InstanceNorm, gamma 1, beta 0, optional residual and
LeakyReLU 0.01), ops.depth_to_space (the ConvTranspose3d shuffle) and ops.concat_channels.

The host does data movement only: the input upload (tile_io.upload pads the channel on the device) and the logits
read-back (tile_io.download).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import ttnn

from .._vendor.tt_med_common.unet import ops, tile_io
from .._vendor.tt_med_common.unet.profiles import Profile as UNetProfile
from .. import swin_plan as sp

DRAM = ttnn.DRAM_MEMORY_CONFIG


@dataclass(frozen=True)
class Profile:
    name: str
    matmul_fidelity: str      # linears and attention matmuls
    conv_fidelity: str        # conv3d (UNETR blocks, patch embedding, upsampling, output)
    residual_dtype: str       # Swin residual stream
    stats_dtype: str          # LayerNorm and softmax inputs
    fused_norm: bool = True   # InstanceNorm as tt-med-common's fused generic_op


PROFILES = {
    "accurate": Profile("accurate", "HiFi4", "HiFi4", "float32", "float32"),
    "fast": Profile("fast", "HiFi2", "HiFi2", "bfloat16", "bfloat16"),
}
DEFAULT_PROFILE = "accurate"
DT = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16}


def _kcfg(device, fidelity: str):
    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=getattr(ttnn.MathFidelity, fidelity),
                                                  math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)


def _tile(t: torch.Tensor, device, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM)


def _index(idx: torch.Tensor, device):
    return ttnn.from_torch(idx.to(torch.int32).reshape(1, -1).contiguous(), dtype=ttnn.uint32,
                           layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM)


class _Lin:
    def __init__(self, lin: sp.Lin, device, kcfg, out_dtype):
        self.w = _tile(lin.w, device)
        self.b = None if lin.b is None else _tile(lin.b.reshape(1, -1), device)
        self.kcfg, self.out_dtype = kcfg, out_dtype

    def __call__(self, x, dtype=None):
        return ttnn.linear(x, self.w, bias=self.b, dtype=dtype or self.out_dtype, compute_kernel_config=self.kcfg,
                           memory_config=DRAM)


class _Norm:
    """Masked LayerNorm (swin_plan.layer_norm) on [..., width] TILE rows, statistics in stats_dtype."""

    def __init__(self, n: sp.Norm, device, kcfg, stats_dtype):
        self.c, self.eps, self.dt, self.kcfg = n.c, n.eps, stats_dtype, kcfg
        self.full = n.c == n.width
        self.gamma = _tile(n.gamma.reshape(1, 1, 1, -1), device, stats_dtype)
        self.beta = _tile(n.beta.reshape(1, 1, 1, -1), device, stats_dtype)
        self.mask = None if self.full else _tile(n.mask.reshape(1, 1, 1, -1), device, stats_dtype)

    def __call__(self, x_in, out_dtype=ttnn.bfloat16):
        x = x_in if x_in.dtype == self.dt else ttnn.typecast(x_in, self.dt)
        mean = ttnn.multiply(ttnn.sum(x, dim=-1, keepdim=True, compute_kernel_config=self.kcfg), 1.0 / self.c)
        xc = ttnn.subtract(x, mean)
        ttnn.deallocate(mean)
        if self.mask is not None:
            xc = ttnn.multiply(xc, self.mask)
        var = ttnn.multiply(ttnn.sum(ttnn.multiply(xc, xc), dim=-1, keepdim=True, compute_kernel_config=self.kcfg),
                            1.0 / self.c)
        r = ttnn.rsqrt(ttnn.add(var, self.eps))
        ttnn.deallocate(var)
        if x is not x_in:
            ttnn.deallocate(x)
        y = ttnn.add(ttnn.multiply(ttnn.multiply(xc, r), self.gamma), self.beta)
        ttnn.deallocate(xc)
        ttnn.deallocate(r)
        if out_dtype == self.dt:
            return y
        yo = ttnn.typecast(y, out_dtype)
        ttnn.deallocate(y)
        return yo


def _add(a, b, dtype):
    """a + b in dtype (each operand cast to it first; the casts are freed, the operands are not)."""
    ta = a if a.dtype == dtype else ttnn.typecast(a, dtype)
    tb = b if b.dtype == dtype else ttnn.typecast(b, dtype)
    out = ttnn.add(ta, tb, memory_config=DRAM)
    for t, src in ((ta, a), (tb, b)):
        if t is not src:
            ttnn.deallocate(t)
    return out


def _gather(rows_tile, idx, zero_row: bool):
    """rows [1, 1, N, W] TILE bf16 -> [1, 1, M, W] TILE bf16: out[i] = rows[idx[i]] (idx N: a zero row)."""
    rm = ttnn.to_layout(rows_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
    if zero_row:
        padded = ttnn.pad(rm, [(0, 0), (0, 0), (0, 1), (0, 0)], 0.0)
        ttnn.deallocate(rm)
        rm = padded
    out = ttnn.embedding(idx, rm, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
    ttnn.deallocate(rm)
    return ttnn.reshape(out, (1, 1, out.shape[-2], out.shape[-1]))


class _Block:
    def __init__(self, blk: sp.Block, st: sp.Stage, device, prof: Profile):
        k = _kcfg(device, prof.matmul_fidelity)
        sd = DT[prof.stats_dtype]
        self.st, self.k = st, k
        self.norm1 = _Norm(blk.norm1, device, k, sd)
        self.norm2 = _Norm(blk.norm2, device, k, sd)
        self.qkv = _Lin(blk.qkv, device, k, ttnn.bfloat16)
        self.proj = _Lin(blk.proj, device, k, ttnn.bfloat16)
        self.fc1 = _Lin(blk.fc1, device, k, ttnn.bfloat16)
        self.fc2 = _Lin(blk.fc2, device, k, ttnn.bfloat16)
        self.part = _index(blk.part, device)
        self.rev = _index(blk.rev, device)
        bias = blk.bias if blk.bias.shape[0] == st.n_win else blk.bias.expand(st.n_win, -1, -1, -1)
        self.bias = _tile(bias, device, ttnn.float32)
        self.res_dt = DT[prof.residual_dtype]
        self.gelu_dt = DT[prof.stats_dtype]

    def __call__(self, x):
        st = self.st
        h = self.norm1(x)
        win = _gather(h, self.part, zero_row=True)
        ttnn.deallocate(h)
        win = ttnn.reshape(win, (st.n_win, st.n_store, st.width))
        qkv = self.qkv(win)
        ttnn.deallocate(win)
        q, kt, v = ttnn.transformer.split_query_key_value_and_split_heads(qkv, num_heads=st.heads, transpose_key=True,
                                                                          memory_config=DRAM)
        ttnn.deallocate(qkv)
        s = ttnn.matmul(q, kt, dtype=ttnn.float32, compute_kernel_config=self.k, memory_config=DRAM)
        ttnn.deallocate(q)
        ttnn.deallocate(kt)
        s2 = ttnn.add(s, self.bias, memory_config=DRAM)
        ttnn.deallocate(s)
        p = ttnn.softmax(s2, dim=-1, numeric_stable=True, compute_kernel_config=self.k, memory_config=DRAM)
        ttnn.deallocate(s2)
        pb = ttnn.typecast(p, ttnn.bfloat16)
        ttnn.deallocate(p)
        ctx = ttnn.matmul(pb, v, dtype=ttnn.bfloat16, compute_kernel_config=self.k, memory_config=DRAM)
        ttnn.deallocate(pb)
        ttnn.deallocate(v)
        ctx2 = ttnn.transformer.concatenate_heads(ctx, memory_config=DRAM)
        ttnn.deallocate(ctx)
        a = self.proj(ctx2)
        ttnn.deallocate(ctx2)
        a = ttnn.reshape(a, (1, 1, st.n_win * st.n_store, st.width))
        back = _gather(a, self.rev, zero_row=False)
        ttnn.deallocate(a)
        x1 = _add(x, back, self.res_dt)
        ttnn.deallocate(back)
        ttnn.deallocate(x)
        h = self.norm2(x1)
        f = self.fc1(h, dtype=self.gelu_dt)
        ttnn.deallocate(h)
        g = ttnn.gelu(f, fast_and_approximate_mode=False, memory_config=DRAM)
        ttnn.deallocate(f)
        if g.dtype != ttnn.bfloat16:
            gb = ttnn.typecast(g, ttnn.bfloat16)
            ttnn.deallocate(g)
            g = gb
        y = self.fc2(g)
        ttnn.deallocate(g)
        out = _add(x1, y, self.res_dt)
        ttnn.deallocate(y)
        ttnn.deallocate(x1)
        return out


class _Stage:
    def __init__(self, st: sp.Stage, device, prof: Profile):
        k = _kcfg(device, prof.matmul_fidelity)
        self.st = st
        self.blocks = [_Block(b, st, device, prof) for b in st.blocks]
        self.merge = _index(st.merge, device)
        self.norm = _Norm(st.merge_norm, device, k, DT[prof.stats_dtype])
        self.red = _Lin(st.merge_red, device, k, DT[prof.residual_dtype])
        self.n8 = st.merge.numel() // 8

    def __call__(self, x):
        for b in self.blocks:
            x = b(x)
        xb = ttnn.typecast(x, ttnn.bfloat16) if x.dtype != ttnn.bfloat16 else x
        rm = ttnn.to_layout(xb, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        if xb is not x:
            ttnn.deallocate(xb)
        ttnn.deallocate(x)
        g = ttnn.embedding(self.merge, rm, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(rm)
        g = ttnn.reshape(g, (1, 1, self.n8, 8 * self.st.width))
        gt = ttnn.to_layout(g, ttnn.TILE_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(g)
        h = self.norm(gt)
        ttnn.deallocate(gt)
        out = self.red(h)
        ttnn.deallocate(h)
        return out


class _ConvNorm:
    """ops.Conv followed by ops.InstanceNormAct without affine."""

    def __init__(self, cw: sp.ConvW, device, prof: Profile, uprof: UNetProfile, slope: Optional[float]):
        self.conv = ops.Conv(device, cw.weight, cw.bias, cw.stride, cw.padding, prof.conv_fidelity, uprof)
        w = cw.weight.shape[0]
        self.norm = ops.InstanceNormAct(device, torch.ones(w), torch.zeros(w), sp.IN_EPS, slope, uprof)

    def __call__(self, x, residual=None):
        y = self.conv(x)
        out = self.norm(y, residual)
        ttnn.deallocate(y)
        return out


class _Res:
    def __init__(self, rb: sp.ResBlock, device, prof, uprof):
        self.c1 = _ConvNorm(rb.conv1, device, prof, uprof, sp.LRELU)
        self.c2 = _ConvNorm(rb.conv2, device, prof, uprof, sp.LRELU)
        self.c3 = None if rb.conv3 is None else _ConvNorm(rb.conv3, device, prof, uprof, None)

    def __call__(self, x):
        h = self.c1(x)
        r = x if self.c3 is None else self.c3(x)
        out = self.c2(h, residual=r)
        ttnn.deallocate(h)
        if r is not x:
            ttnn.deallocate(r)
        return out


class _Up:
    def __init__(self, ub: sp.UpBlock, device, prof, uprof):
        self.up = ops.Conv(device, ub.up.weight, None, (1, 1, 1), (0, 0, 0), prof.conv_fidelity, uprof)
        self.width = ub.up_width
        self.res = _Res(ub.res, device, prof, uprof)

    def __call__(self, x, skip):
        y = self.up(x)
        u = ops.depth_to_space(y, (2, 2, 2), self.width)
        ttnn.deallocate(y)
        cat = ops.concat_channels(u, skip)
        ttnn.deallocate(u)
        out = self.res(cat)
        ttnn.deallocate(cat)
        return out


class TtSwinUNETR:
    def __init__(self, plan: sp.SwinPlan, device, profile: str = DEFAULT_PROFILE):
        self.plan, self.device = plan, device
        self.prof = PROFILES[profile] if isinstance(profile, str) else profile
        p = self.prof
        self.uprof = UNetProfile(p.name, conv_fidelity=p.conv_fidelity, upsample_fidelity=p.conv_fidelity,
                                 head_fidelity=p.conv_fidelity, fp32_dest_acc=True, norm_dtype="float32",
                                 norm_fidelity="HiFi4", fused_norm=p.fused_norm)
        k = _kcfg(device, p.matmul_fidelity)
        self.patch = ops.Conv(device, plan.patch.weight, plan.patch.bias, plan.patch.stride, plan.patch.padding,
                              p.conv_fidelity, self.uprof)
        self.stages = [_Stage(st, device, p) for st in plan.stages]
        self.proj_out = [_Norm(n, device, k, DT[p.stats_dtype]) for n in plan.proj_out]
        self.enc = {n: _Res(rb, device, p, self.uprof) for n, rb in plan.encoders.items()}
        self.dec = {n: _Up(ub, device, p, self.uprof) for n, ub in plan.decoders.items()}
        self.out = ops.Conv(device, plan.out.weight, plan.out.bias, (1, 1, 1), (0, 0, 0), p.conv_fidelity, self.uprof)
        self.num_classes = plan.out_channels
        self.res_dt = DT[p.residual_dtype]
        self.stage_seconds: Dict[str, float] = {}

    def _hs(self, rows, i: int, dims):
        h = self.proj_out[i](rows)
        rm = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(h)
        return ttnn.reshape(rm, (1, *dims, rm.shape[-1]))

    def forward_device(self, x, keep: bool = False) -> Dict[str, object]:
        """x: device [1, *roi, 32] bf16 row-major (tile_io.upload). Returns {'logits': [1, *roi, C']} (and every stage
        output with keep, each synchronized and timed in stage_seconds)."""
        out, self.stage_seconds = {}, {}
        t0 = [time.perf_counter()]

        def mark(name, t):
            if keep:
                ttnn.synchronize_device(self.device)
                self.stage_seconds[name] = time.perf_counter() - t0[0]
                t0[0] = time.perf_counter()
                out[name] = t

        pe = self.patch(x)
        dims = tuple(pe.shape)[1:4]
        rows = ttnn.to_layout(ttnn.reshape(pe, (1, 1, dims[0] * dims[1] * dims[2], pe.shape[-1])), ttnn.TILE_LAYOUT,
                              memory_config=DRAM)
        ttnn.deallocate(pe)
        if rows.dtype != self.res_dt:
            rows = ttnn.typecast(rows, self.res_dt)
        hs = [self._hs(rows, 0, dims)]
        mark("hs0", hs[0])
        for i, (stage, st) in enumerate(zip(self.stages, self.plan.stages)):
            rows = stage(rows)
            hs.append(self._hs(rows, i + 1, st.out_dims))
            mark(f"hs{i + 1}", hs[-1])
        ttnn.deallocate(rows)
        e = self.enc
        e0 = e["encoder1"](x)
        mark("encoder1", e0)
        e1 = e["encoder2"](hs[0])
        mark("encoder2", e1)
        e2 = e["encoder3"](hs[1])
        mark("encoder3", e2)
        e3 = e["encoder4"](hs[2])
        mark("encoder4", e3)
        d4 = e["encoder10"](hs[4])
        mark("encoder10", d4)
        d = self.dec
        d3 = d["decoder5"](d4, hs[3])
        mark("decoder5", d3)
        d2 = d["decoder4"](d3, e3)
        mark("decoder4", d2)
        d1 = d["decoder3"](d2, e2)
        mark("decoder3", d1)
        d0 = d["decoder2"](d1, e1)
        mark("decoder2", d0)
        o = d["decoder1"](d0, e0)
        mark("decoder1", o)
        y = self.out(o)
        if not keep:
            for t in (*hs, e0, e1, e2, e3, d4, d3, d2, d1, d0, o):
                ttnn.deallocate(t)
        out["logits"] = y
        return out

    def upload(self, x: torch.Tensor):
        return tile_io.upload(x, self.device)

    def __call__(self, x: torch.Tensor, with_hs4: bool = False):
        """Host fp32 [1, 1, *roi] -> host fp32 logits [1, K, *roi] (and hs4 [1, 768, 3, 3, 3] with with_hs4)."""
        xd = self.upload(x)
        try:
            res = self.forward_device(xd, keep=with_hs4)
        finally:
            ttnn.deallocate(xd)
        logits = tile_io.download(res["logits"], self.num_classes)
        ttnn.deallocate(res["logits"])
        if not with_hs4:
            return logits
        stages = self.read_stages(res)
        return logits, stages["hs4"]

    def read_stages(self, res: Dict[str, object]) -> Dict[str, torch.Tensor]:
        """Device stage outputs -> {name: host fp32 in MONAI's layout [1, C, D, H, W]} (frees them)."""
        bufs = {f"hs{i}": b for i, b in enumerate(self.plan.hs_bufs)}
        bufs.update({n: rb.out for n, rb in self.plan.encoders.items()})
        bufs.update({n: ub.res.out for n, ub in self.plan.decoders.items()})
        out = {}
        for name, t in res.items():
            if name == "logits":
                continue
            host = ttnn.to_torch(t).float()
            ttnn.deallocate(t)
            out[name] = host[..., list(bufs[name].positions)].permute(0, 4, 1, 2, 3).contiguous()
        return out

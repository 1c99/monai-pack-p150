"""MONAI SwinUNETR (the BTCV bundle's network_def) as the host-side plan of the device port. No ttnn here.

`plan_swin_unetr(net, roi)` reads the MONAI module once and returns a `SwinPlan`: every weight in the stored layout the
card uses, the index tables of the token rearrangements and the attention biases. `run_torch(plan, x)` executes the plan
in torch with exactly the steps of the device (`tt/swin.py`), so a host test can prove the decomposition against
MONAI's own forward and the device test then measures only the arithmetic.

Stored layout. Every activation keeps its channels in blocks of 32 (`pad32`); the real channels sit at fixed stored
positions and every padded channel is exactly zero through every layer (zero weight rows, zero bias, zero gamma and
beta). Tokens of the Swin encoder are rows of a [N, width] matrix in grid order (d, h, w), which is also the conv
engine's channels-last [1, D, H, W, width] order, so passing a hidden state to the conv path is a reshape.

Token rearrangements as row gathers. MONAI's F.pad (to whole windows), torch.roll (shifted windows), window_partition,
window_reverse, the crop back and PatchMerging's eight strided slices are permutations of token rows, with padding rows
that are zero. Each becomes one index table: output row i = input row idx[i], where idx = N selects an appended zero
row. The tables are made by running MONAI's own functions (window_partition, window_reverse, torch.roll, F.pad, and the
slice list of PatchMerging) on a tensor of row numbers, so they equal MONAI's data movement by construction. On the
card each table is one ttnn.embedding call (a row gather).

Windows are padded from n = prod(window) tokens to n_store = pad32(n) slots (343 -> 352, 216 -> 224) so the attention
matmuls see whole tiles. Padded slots read the zero row; their keys get -1e9 in the bias, so they carry no weight, and
their query rows are never read back.

Attention: q, k, v as heads of hd real dims stored in 32 (hd = 16 at every stage of this network), q pre-scaled by
hd^-0.5 = 0.25 (a power of two: exact). The additive bias is MONAI's relative position bias,
`table[index[:n, :n]]` (MONAI's own indexing, including at the last stage where the window shrinks to the 6^3 grid),
plus, for shifted windows, MONAI's compute_mask (0 / -100) on the padded grid. Non-shifted blocks share one bias for
all windows.

LayerNorm runs on the real channels only: mean = sum / c (padded channels are zero), centered values masked to the
real channels, var = sum of squares / c, then gamma and beta (zero on padded channels). PatchMerging's LayerNorm over
8c reads the eight gathered copies, each with its own padded tail at stage 1. proj_out (normalize=True) is the same
LayerNorm without affine (gamma = the real-channel mask, beta = 0).

The conv path (UnetrBasicBlock / UnetrUpBlock / UnetOutBlock) is MONAI's UnetResBlock: conv3d without bias,
InstanceNorm3d without affine (eps 1e-5), LeakyReLU 0.01, a 1x1 conv + InstanceNorm on the residual when the channel
count changes; ConvTranspose3d k2 s2 as a 1x1 conv to 8 * width channels in (kd, kh, kw, c) order and a depth-to-space
shuffle. Concat keeps each half's real channels at its own stored positions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

Vec3 = Tuple[int, int, int]
ALIGN = 32
KEY_PAD_BIAS = -1e9
LN_EPS = 1e-5
IN_EPS = 1e-5
LRELU = 0.01


def pad32(c: int) -> int:
    return -(-c // ALIGN) * ALIGN


# --- stored-layout pieces -------------------------------------------------------------------------------------------

@dataclass
class Lin:
    """y = x @ w + b on stored rows. w: fp32 [in_width, out_width]; b: fp32 [out_width] or None."""
    w: torch.Tensor
    b: Optional[torch.Tensor]


@dataclass
class Norm:
    """LayerNorm over the `c` real channels of a `width`-wide stored row; gamma, beta fp32 [width] (zero off `mask`)."""
    c: int
    width: int
    gamma: torch.Tensor
    beta: torch.Tensor
    mask: torch.Tensor          # fp32 [width], 1 on real channels
    eps: float = LN_EPS


@dataclass
class Block:
    norm1: Norm
    qkv: Lin                    # [width, 3 * heads * 32]: q heads, then k heads, then v heads; hd real of 32 each
    proj: Lin                   # [heads * 32, width]
    norm2: Norm
    fc1: Lin
    fc2: Lin
    part: torch.Tensor          # int64 [n_win * n_store]: grid row of each window slot (N: the zero row)
    rev: torch.Tensor           # int64 [N]: window slot of each grid row
    bias: torch.Tensor          # fp32 [1 or n_win, heads, n_store, n_store]
    shifted: bool


@dataclass
class Stage:
    dims: Vec3                  # grid of the blocks
    c: int
    width: int
    heads: int
    window: Vec3
    n_win: int
    n_tok: int
    n_store: int
    blocks: List[Block]
    merge: torch.Tensor         # int64 [N8 * 8]: grid row of each merged slot, slot order (out row, slice j)
    merge_norm: Norm            # over 8 * c real of 8 * width stored
    merge_red: Lin              # [8 * width, pad32(2c)], no bias
    out_dims: Vec3


@dataclass
class ConvW:
    """One conv3d in the stored layout: weight fp32 [out_width, in_width, k, k, k], bias fp32 [out_width] or None."""
    weight: torch.Tensor
    bias: Optional[torch.Tensor]
    stride: Vec3 = (1, 1, 1)
    padding: Vec3 = (0, 0, 0)


@dataclass
class Buf:
    width: int
    positions: Tuple[int, ...]  # stored channel of each real channel


@dataclass
class ResBlock:
    """MONAI UnetResBlock: lrelu(IN(conv2(lrelu(IN(conv1 x)))) + (IN(conv3 x) or x))."""
    conv1: ConvW
    conv2: ConvW
    conv3: Optional[ConvW]
    out: Buf


@dataclass
class UpBlock:
    """MONAI UnetrUpBlock: ConvTranspose3d k2 s2 (as a 1x1 conv + depth-to-space), concat with the skip, ResBlock."""
    up: ConvW                   # [8 * up_width, in_width, 1, 1, 1], channel order (kd, kh, kw, c)
    up_width: int
    res: ResBlock


@dataclass
class SwinPlan:
    roi: Vec3
    in_channels: int
    out_channels: int
    patch: ConvW                # Conv3d k2 s2 + bias, stored [width0, 32, 2, 2, 2]
    stages: List[Stage]
    proj_out: List[Norm]        # LayerNorm without affine of hs[0..4]
    hs_bufs: List[Buf]
    encoders: Dict[str, ResBlock]
    decoders: Dict[str, UpBlock]
    out: ConvW                  # 1x1, bias; stored [pad32(K), width, 1, 1, 1]
    in_buf: Buf = field(default_factory=lambda: Buf(ALIGN, (0,)))


# --- helpers --------------------------------------------------------------------------------------------------------

def _front(c: int) -> Buf:
    return Buf(pad32(c), tuple(range(c)))


def _cat(a: Buf, b: Buf) -> Buf:
    return Buf(a.width + b.width, a.positions + tuple(a.width + p for p in b.positions))


def scatter_conv(w: torch.Tensor, src: Buf, out: Buf) -> torch.Tensor:
    """MONAI conv weight [cout, cin, *k] -> stored [out.width, src.width, *k] reading src.positions, writing out.positions."""
    cout, cin = w.shape[:2]
    assert cin == len(src.positions) and cout == len(out.positions), (w.shape, src, out)
    s = torch.zeros((out.width, src.width) + tuple(w.shape[2:]), dtype=torch.float64)
    s[torch.tensor(out.positions)[:, None], torch.tensor(src.positions)[None, :]] = w.double()
    return s.float()


def _scatter_vec(v: torch.Tensor, buf: Buf) -> torch.Tensor:
    s = torch.zeros(buf.width, dtype=torch.float64)
    s[list(buf.positions)] = v.double()
    return s.float()


def _mask(buf: Buf) -> torch.Tensor:
    return _scatter_vec(torch.ones(len(buf.positions)), buf)


def _norm(c: int, buf: Buf, gamma: Optional[torch.Tensor], beta: Optional[torch.Tensor], eps: float) -> Norm:
    m = _mask(buf)
    g = m.clone() if gamma is None else _scatter_vec(gamma.detach(), buf)
    b = torch.zeros(buf.width) if beta is None else _scatter_vec(beta.detach(), buf)
    return Norm(c, buf.width, g, b, m, eps)


def _lin(weight: torch.Tensor, bias: Optional[torch.Tensor], src: Buf, out: Buf) -> Lin:
    """nn.Linear weight [out, in] -> stored [src.width, out.width]."""
    w = scatter_conv(weight.detach()[:, :, None, None, None], src, out)[:, :, 0, 0, 0].t().contiguous()
    return Lin(w, None if bias is None else _scatter_vec(bias.detach(), out))


def _heads_buf(heads: int, hd: int) -> Buf:
    return Buf(heads * ALIGN, tuple(h * ALIGN + j for h in range(heads) for j in range(hd)))


def _qkv_buf(heads: int, hd: int) -> Buf:
    one = _heads_buf(heads, hd)
    return Buf(3 * one.width, tuple(p + part * one.width for part in range(3) for p in one.positions))


def get_window_size(dims: Sequence[int], window: Sequence[int], shift: Sequence[int]):
    """MONAI swin_unetr.get_window_size, called through MONAI in plan_swin_unetr; this copy is for type clarity only."""
    from monai.networks.nets.swin_unetr import get_window_size as g
    return g(tuple(dims), tuple(window), tuple(shift))


# --- index tables (MONAI's own data movement applied to row numbers) ------------------------------------------------

def partition_index(dims: Vec3, window: Vec3, shift: Vec3, n_store: int) -> torch.Tensor:
    """Window slot -> grid row, for MONAI forward_part1: F.pad to whole windows, roll by -shift, window_partition."""
    from monai.networks.nets.swin_unetr import window_partition
    d, h, w = dims
    n = d * h * w
    rows = torch.arange(n, dtype=torch.float64).view(1, d, h, w, 1)
    pd, ph, pw = ((wi - s % wi) % wi for s, wi in zip(dims, window))
    rows = F.pad(rows, (0, 0, 0, pw, 0, ph, 0, pd), value=float(n))
    if any(s > 0 for s in shift):
        rows = torch.roll(rows, shifts=tuple(-s for s in shift), dims=(1, 2, 3))
    win = window_partition(rows, window)[..., 0]                           # [n_win, n_tok]
    win = F.pad(win, (0, n_store - win.shape[1]), value=float(n))
    return win.reshape(-1).long()


def reverse_index(dims: Vec3, window: Vec3, shift: Vec3, n_store: int) -> torch.Tensor:
    """Grid row -> window slot, for MONAI forward_part1: window_reverse, roll by +shift, crop to the grid."""
    from monai.networks.nets.swin_unetr import window_reverse
    d, h, w = dims
    dp, hp, wp = (-(-s // wi) * wi for s, wi in zip(dims, window))
    n_win = (dp // window[0]) * (hp // window[1]) * (wp // window[2])
    n_tok = window[0] * window[1] * window[2]
    slots = torch.arange(n_win * n_store, dtype=torch.float64).view(n_win, n_store, 1)[:, :n_tok]
    x = window_reverse(slots.reshape(n_win, *window, 1), window, [1, dp, hp, wp])
    if any(s > 0 for s in shift):
        x = torch.roll(x, shifts=tuple(shift), dims=(1, 2, 3))
    return x[:, :d, :h, :w, 0].reshape(-1).long()


def merge_index(dims: Vec3) -> torch.Tensor:
    """Merged slot (out row, j) -> grid row, for MONAI PatchMerging (3D), its eight slices in its own order."""
    from monai.networks.nets.swin_unetr import PatchMerging
    d, h, w = dims
    n = d * h * w
    rows = torch.arange(n, dtype=torch.float64).view(1, d, h, w, 1)
    pm = PatchMerging(dim=1, norm_layer=nn.Identity, spatial_dims=3)
    pm.reduction = nn.Identity()
    pm.norm = nn.Identity()
    pad = (h % 2 == 1) or (w % 2 == 1) or (d % 2 == 1)
    if pad:
        rows = F.pad(rows, (0, 0, 0, w % 2, 0, h % 2, 0, d % 2), value=float(n))
    out = pm(rows)                                                          # [1, d2, h2, w2, 8]
    return out.reshape(-1).long()


def attention_bias(attn: nn.Module, n: int, n_store: int, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """MONAI WindowAttention's additive bias for n tokens (fp32), plus mask [n_win, n, n], padded to n_store slots."""
    rpb = attn.relative_position_bias_table[attn.relative_position_index.clone()[:n, :n].reshape(-1)].reshape(n, n, -1)
    rpb = rpb.permute(2, 0, 1).contiguous().detach().float()                # [heads, n, n]
    b = rpb.unsqueeze(0) if mask is None else rpb.unsqueeze(0) + mask.float().unsqueeze(1)
    out = torch.zeros(b.shape[0], b.shape[1], n_store, n_store)
    out[:, :, :n, :n] = b
    out[:, :, :, n:] = KEY_PAD_BIAS
    return out


# --- plan -----------------------------------------------------------------------------------------------------------

def _res_block(m: nn.Module, src: Buf, cout: int) -> ResBlock:
    out = _front(cout)
    c1 = ConvW(scatter_conv(m.conv1.conv.weight.detach(), src, out), None, (1, 1, 1), (1, 1, 1))
    c2 = ConvW(scatter_conv(m.conv2.conv.weight.detach(), out, out), None, (1, 1, 1), (1, 1, 1))
    c3 = None
    if getattr(m, "conv3", None) is not None:
        c3 = ConvW(scatter_conv(m.conv3.conv.weight.detach(), src, out), None)
    for conv in (m.conv1.conv, m.conv2.conv):
        assert tuple(conv.stride) == (1, 1, 1) and conv.bias is None
    for nm in ("norm1", "norm2") + (("norm3",) if c3 is not None else ()):
        norm = getattr(m, nm)
        assert isinstance(norm, nn.InstanceNorm3d) and not norm.affine and norm.eps == IN_EPS, norm
    assert abs(m.lrelu.negative_slope - LRELU) < 1e-12
    return ResBlock(c1, c2, c3, out)


def _up_block(m: nn.Module, src: Buf, skip: Buf, cout: int) -> UpBlock:
    w = m.transp_conv.conv.weight.detach()                                   # [cin, cout, 2, 2, 2]
    assert tuple(w.shape[2:]) == (2, 2, 2) and m.transp_conv.conv.bias is None
    up_buf = _front(cout)
    # 1x1 conv weight [P * up_width, cin]: output channel (p, c) = sum_i x_i * w[i, c, kd, kh, kw], p = (kd, kh, kw)
    stored = torch.zeros(8 * up_buf.width, src.width, 1, 1, 1)
    for p, (kd, kh, kw) in enumerate((a, b, c) for a in range(2) for b in range(2) for c in range(2)):
        tap = w[:, :, kd, kh, kw].t()                                         # [cout, cin]
        stored[p * up_buf.width:(p + 1) * up_buf.width] = scatter_conv(tap[:, :, None, None, None], src, up_buf)
    cat = _cat(up_buf, skip)
    return UpBlock(ConvW(stored, None), up_buf.width, _res_block(m.conv_block, cat, cout))


def _stage_blocks(layer: nn.Module, dims: Vec3, c: int, buf: Buf) -> Tuple[List[Block], dict]:
    from monai.networks.nets.swin_unetr import compute_mask
    blocks = []
    info = {}
    for blk in layer.blocks:
        heads = blk.attn.num_heads
        hd = c // heads
        assert hd <= ALIGN and blk.attn.scale == hd ** -0.5
        window, shift = get_window_size(dims, blk.window_size, blk.shift_size)
        n_tok = window[0] * window[1] * window[2]
        n_store = pad32(n_tok)
        dp, hp, wp = (-(-s // wi) * wi for s, wi in zip(dims, window))
        n_win = (dp // window[0]) * (hp // window[1]) * (wp // window[2])
        shifted = any(s > 0 for s in shift)
        # BasicLayer builds the mask from the layer's shift size (not the block's) on the padded grid
        _, layer_shift = get_window_size(dims, layer.window_size, layer.shift_size)
        mask = compute_mask([dp, hp, wp], window, layer_shift, torch.device("cpu")) if shifted else None
        qkv_buf = _qkv_buf(heads, hd)
        att = blk.attn
        qw = att.qkv.weight.detach().clone().double()
        qb = att.qkv.bias.detach().clone().double()
        qw[:c] *= att.scale                                                 # q * hd^-0.5 (0.25 here): exact
        qb[:c] *= att.scale
        assert isinstance(blk.mlp.fn, nn.GELU) and blk.mlp.fn.approximate == "none"
        assert blk.norm1.eps == LN_EPS and blk.norm2.eps == LN_EPS
        blocks.append(Block(
            norm1=_norm(c, buf, blk.norm1.weight, blk.norm1.bias, LN_EPS),
            qkv=_lin(qw.float(), qb.float(), buf, qkv_buf),
            proj=_lin(att.proj.weight, att.proj.bias, _heads_buf(heads, hd), buf),
            norm2=_norm(c, buf, blk.norm2.weight, blk.norm2.bias, LN_EPS),
            fc1=_lin(blk.mlp.linear1.weight, blk.mlp.linear1.bias, buf, _front(blk.mlp.linear1.out_features)),
            fc2=_lin(blk.mlp.linear2.weight, blk.mlp.linear2.bias, _front(blk.mlp.linear1.out_features), buf),
            part=partition_index(dims, window, shift, n_store),
            rev=reverse_index(dims, window, shift, n_store),
            bias=attention_bias(att, n_tok, n_store, mask),
            shifted=shifted))
        info = dict(heads=heads, window=tuple(window), n_win=n_win, n_tok=n_tok, n_store=n_store)
    return blocks, info


def plan_swin_unetr(net: nn.Module, roi: Sequence[int] = (96, 96, 96)) -> SwinPlan:
    from monai.networks.nets.swin_unetr import PatchMerging
    vit = net.swinViT
    assert net.normalize and not getattr(vit, "use_v2", False)
    pe = vit.patch_embed.proj
    assert tuple(pe.kernel_size) == (2, 2, 2) and tuple(pe.stride) == (2, 2, 2) and vit.patch_embed.norm is None
    roi = tuple(int(v) for v in roi)
    c0 = pe.out_channels
    b0 = _front(c0)
    patch = ConvW(scatter_conv(pe.weight.detach(), Buf(ALIGN, (0,)), b0), _scatter_vec(pe.bias.detach(), b0), (2, 2, 2))
    dims = tuple(r // 2 for r in roi)
    stages, proj_out, hs_bufs = [], [_norm(c0, b0, None, None, LN_EPS)], [b0]
    c, buf = c0, b0
    for li in range(1, 5):
        layer = getattr(vit, f"layers{li}")[0]
        blocks, info = _stage_blocks(layer, dims, c, buf)
        ds = layer.downsample
        assert type(ds) is PatchMerging, type(ds)
        midx = merge_index(dims)
        cat8 = Buf(8 * buf.width, tuple(j * buf.width + p for j in range(8) for p in buf.positions))
        out_buf = _front(2 * c)
        stages.append(Stage(dims=dims, c=c, width=buf.width, blocks=blocks, merge=midx,
                            merge_norm=_norm(8 * c, cat8, ds.norm.weight, ds.norm.bias, ds.norm.eps),
                            merge_red=_lin(ds.reduction.weight, None, cat8, out_buf),
                            out_dims=tuple(-(-s // 2) for s in dims), **info))
        dims, c, buf = stages[-1].out_dims, 2 * c, out_buf
        proj_out.append(_norm(c, buf, None, None, LN_EPS))
        hs_bufs.append(buf)
    hs = hs_bufs
    encoders = {
        "encoder1": _res_block(net.encoder1.layer, Buf(ALIGN, (0,)), net.encoder1.layer.conv1.conv.out_channels),
        "encoder2": _res_block(net.encoder2.layer, hs[0], len(hs[0].positions)),
        "encoder3": _res_block(net.encoder3.layer, hs[1], len(hs[1].positions)),
        "encoder4": _res_block(net.encoder4.layer, hs[2], len(hs[2].positions)),
        "encoder10": _res_block(net.encoder10.layer, hs[4], len(hs[4].positions)),
    }
    decoders = {}
    prev = encoders["encoder10"].out
    for name, skip in (("decoder5", hs[3]), ("decoder4", encoders["encoder4"].out),
                       ("decoder3", encoders["encoder3"].out), ("decoder2", encoders["encoder2"].out),
                       ("decoder1", encoders["encoder1"].out)):
        m = getattr(net, name)
        decoders[name] = _up_block(m, prev, skip, m.transp_conv.conv.out_channels)
        prev = decoders[name].res.out
    oc = net.out.conv.conv
    k = oc.out_channels
    out = ConvW(scatter_conv(oc.weight.detach(), prev, _front(k)), _scatter_vec(oc.bias.detach(), _front(k)))
    return SwinPlan(roi=roi, in_channels=1, out_channels=k, patch=patch, stages=stages, proj_out=proj_out,
                    hs_bufs=hs_bufs, encoders=encoders, decoders=decoders, out=out)


# --- the plan in torch, step for step as on the card -----------------------------------------------------------------

def layer_norm(x: torch.Tensor, n: Norm) -> torch.Tensor:
    """x [..., width] stored rows; the device's masked LayerNorm."""
    mean = x.sum(-1, keepdim=True) / n.c
    xc = (x - mean) * n.mask
    var = (xc * xc).sum(-1, keepdim=True) / n.c
    return xc * torch.rsqrt(var + n.eps) * n.gamma + n.beta


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Row gather with idx == len(x) selecting a zero row (ttnn.embedding on [x; 0])."""
    return torch.cat([x, x.new_zeros(1, x.shape[1])], 0)[idx]


def linear(x: torch.Tensor, lin: Lin) -> torch.Tensor:
    y = x @ lin.w
    return y if lin.b is None else y + lin.b


def block_forward(x: torch.Tensor, blk: Block, st: Stage) -> torch.Tensor:
    """x: [N, width] fp32 grid rows -> the block's output rows."""
    heads, ns = st.heads, st.n_store
    h = layer_norm(x, blk.norm1)
    win = gather(h, blk.part).view(st.n_win, ns, st.width)
    qkv = linear(win, blk.qkv).view(st.n_win, ns, 3, heads, ALIGN).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]                                        # [n_win, heads, ns, 32]
    s = q @ k.transpose(-1, -2) + blk.bias
    p = torch.softmax(s, -1)
    ctx = (p @ v).permute(0, 2, 1, 3).reshape(st.n_win * ns, heads * ALIGN)
    a = linear(ctx, blk.proj)
    x = x + gather(a, blk.rev)
    h = layer_norm(x, blk.norm2)
    return x + linear(F.gelu(linear(h, blk.fc1)), blk.fc2)


def stage_forward(x: torch.Tensor, st: Stage) -> torch.Tensor:
    for blk in st.blocks:
        x = block_forward(x, blk, st)
    m = gather(x, st.merge).view(-1, 8 * st.width)
    return linear(layer_norm(m, st.merge_norm), st.merge_red)


def _ndhwc(rows: torch.Tensor, dims: Vec3) -> torch.Tensor:
    return rows.reshape(1, *dims, rows.shape[-1])


def conv(x: torch.Tensor, cw: ConvW) -> torch.Tensor:
    """x [1, D, H, W, width] -> conv3d in the stored layout."""
    y = F.conv3d(x.permute(0, 4, 1, 2, 3), cw.weight, cw.bias, cw.stride, cw.padding)
    return y.permute(0, 2, 3, 4, 1)


def instance_norm(x: torch.Tensor, residual: Optional[torch.Tensor] = None, act: bool = True) -> torch.Tensor:
    mean = x.mean((1, 2, 3), keepdim=True)
    var = ((x - mean) ** 2).mean((1, 2, 3), keepdim=True)
    y = (x - mean) * torch.rsqrt(var + IN_EPS)
    if residual is not None:
        y = y + residual
    return F.leaky_relu(y, LRELU) if act else y


def res_block(x: torch.Tensor, rb: ResBlock) -> torch.Tensor:
    h = instance_norm(conv(x, rb.conv1))
    r = x if rb.conv3 is None else instance_norm(conv(x, rb.conv3), act=False)
    return instance_norm(conv(h, rb.conv2), residual=r)


def depth_to_space(y: torch.Tensor, width: int) -> torch.Tensor:
    """[1, D, H, W, 8 * width] with channel order (kd, kh, kw, c) -> [1, 2D, 2H, 2W, width] (ops.depth_to_space)."""
    n, d, h, w, _ = y.shape
    y = y.reshape(n, d, h, w, 2, 2, 2, width).permute(0, 1, 4, 2, 5, 3, 6, 7)
    return y.reshape(n, 2 * d, 2 * h, 2 * w, width)


def up_block(x: torch.Tensor, skip: torch.Tensor, ub: UpBlock) -> torch.Tensor:
    u = depth_to_space(conv(x, ub.up), ub.up_width)
    return res_block(torch.cat([u, skip], -1), ub.res)


def store_input(x: torch.Tensor) -> torch.Tensor:
    """[1, 1, *roi] -> [1, *roi, 32] (channel 0 real)."""
    return F.pad(x.permute(0, 2, 3, 4, 1), (0, ALIGN - x.shape[1]))


def run_torch(plan: SwinPlan, x: torch.Tensor, keep: bool = False):
    """x: [1, 1, *roi] fp32 -> logits [1, K, *roi] (and, with keep, {name: MONAI-layout tensor} of every stage)."""
    assert tuple(x.shape[2:]) == plan.roi
    xs = store_input(x if x.dtype in (torch.float32, torch.float64) else x.float())
    keep_d = {}
    t = conv(xs, plan.patch)                                                # [1, 48^3, width0]
    dims = t.shape[1:4]
    rows = t.reshape(-1, t.shape[-1])
    hs = [_ndhwc(layer_norm(rows, plan.proj_out[0]), dims)]
    for i, st in enumerate(plan.stages):
        rows = stage_forward(rows, st)
        hs.append(_ndhwc(layer_norm(rows, plan.proj_out[i + 1]), st.out_dims))
    enc = plan.encoders
    e0 = res_block(xs, enc["encoder1"])
    e1 = res_block(hs[0], enc["encoder2"])
    e2 = res_block(hs[1], enc["encoder3"])
    e3 = res_block(hs[2], enc["encoder4"])
    d4 = res_block(hs[4], enc["encoder10"])
    dec = plan.decoders
    d3 = up_block(d4, hs[3], dec["decoder5"])
    d2 = up_block(d3, e3, dec["decoder4"])
    d1 = up_block(d2, e2, dec["decoder3"])
    d0 = up_block(d1, e1, dec["decoder2"])
    o = up_block(d0, e0, dec["decoder1"])
    y = conv(o, plan.out)
    logits = y[..., :plan.out_channels].permute(0, 4, 1, 2, 3).contiguous()
    if keep:
        def real(t, buf):
            return t[..., list(buf.positions)].permute(0, 4, 1, 2, 3).contiguous()
        for i, h in enumerate(hs):
            keep_d[f"hs{i}"] = real(h, plan.hs_bufs[i])
        for name, t_, b in (("encoder1", e0, enc["encoder1"].out), ("encoder2", e1, enc["encoder2"].out),
                            ("encoder3", e2, enc["encoder3"].out), ("encoder4", e3, enc["encoder4"].out),
                            ("encoder10", d4, enc["encoder10"].out), ("decoder5", d3, dec["decoder5"].res.out),
                            ("decoder4", d2, dec["decoder4"].res.out), ("decoder3", d1, dec["decoder3"].res.out),
                            ("decoder2", d0, dec["decoder2"].res.out), ("decoder1", o, dec["decoder1"].res.out)):
            keep_d[name] = real(t_, b)
        return logits, keep_d
    return logits


def monai_stages(net: nn.Module, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """MONAI's own forward with the same stage names as run_torch(keep=True), plus 'logits'."""
    out = {}
    with torch.inference_mode():
        hs = net.swinViT(x, net.normalize)
        for i, h in enumerate(hs):
            out[f"hs{i}"] = h
        out["encoder1"] = net.encoder1(x)
        out["encoder2"] = net.encoder2(hs[0])
        out["encoder3"] = net.encoder3(hs[1])
        out["encoder4"] = net.encoder4(hs[2])
        out["encoder10"] = net.encoder10(hs[4])
        out["decoder5"] = net.decoder5(out["encoder10"], hs[3])
        out["decoder4"] = net.decoder4(out["decoder5"], out["encoder4"])
        out["decoder3"] = net.decoder3(out["decoder4"], out["encoder3"])
        out["decoder2"] = net.decoder2(out["decoder3"], out["encoder2"])
        out["decoder1"] = net.decoder1(out["decoder2"], out["encoder1"])
        out["logits"] = net.out(out["decoder1"])
    return out

"""MONAI's UNet (`monai.networks.nets.UNet`, 3D) as a flat list of conv3d layers for the TTNN engine (no ttnn here).

`plan_unet(net, roi)` reads the module once on the host and returns a `Plan`. Every `Conv` node is one ttnn conv3d:
- BatchNorm (eval) folded into the conv weight and bias, in float64: w' = w * g / sqrt(v + eps), b' = (b - m) * that
  + beta. Dropout is the identity in eval.
- the activation after it: a one-parameter PReLU is leaky_relu with slope a (ReLU: 0, LeakyReLU: its slope).
- an optional residual add after the activation (MONAI ResidualUnit: conv path + residual path).
- ConvTranspose3d (k3 s2 p1 op1 in MONAI UNet) as the sub-pixel conv of `subpixel.py`: zero-pad the input by one
  voxel at the end of each axis, a 2x2x2 conv to 8 * Cout channels, then the engine's depth-to-space shuffle.
`Cat` nodes are MONAI SkipConnection: torch.cat([x, submodule(x)], 1).

Channels are stored in blocks of 32 (conv3d needs it). A buffer keeps its real channels at fixed stored positions:
conv outputs at the front, a concat at the front of each half, and every weight reads its input at those positions,
so the padded channels stay exactly zero through every layer (zero weight, zero bias, leaky_relu(0) = 0).

Two exact layout folds (`subpixel.py`) keep the 96^3 levels off the card, where 1 or 2 real channels would pay for 32:
- input fold: the network input [1, 1, 96^3] goes up as 8 channels at 49^3 (`space_to_depth`, shifted by the conv
  padding), and the two stride-2 convs that read it become 2x2x2 stride-1 convs on it.
- output fold: the top ConvTranspose3d (32 -> 2) keeps its 16-channel sub-pixel output at 48^3 without the shuffle,
  the last 3x3x3 conv (2 -> 2) runs on that layout as a 16 -> 16 conv (`s2d_weight`), and the host does the final
  depth-to-space when it reads the logits.
Both are on by default and can be turned off; the host tests check every variant against MONAI's own forward.

`Plan.run_torch` runs the node list in torch exactly as the device does (stored layout, padded channels, the same
weights before the bf16 cast), so a host test proves the folding, the padding layout and the decompositions, and a
device test then measures only the arithmetic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from .arch import UnsupportedArchitecture
from .subpixel import depth_to_space, s2d_strided_weight, s2d_weight, space_to_depth, subpixel_weight

Vec3 = Tuple[int, int, int]
ALIGN = 32
ONE: Vec3 = (1, 1, 1)
FOLD_MAX_CHANNELS = 4        # fold when 8 * C real channels fit one 32-channel block


def pad32(c: int) -> int:
    return -(-c // ALIGN) * ALIGN


@dataclass(frozen=True)
class Buf:
    """A stored tensor: [1, width, *dhw] on the host, [1, *dhw, width] on the device."""
    width: int                       # stored channels, a multiple of 32
    positions: Tuple[int, ...]       # stored channel of each real channel; coarse order (rd, rh, rw, c) when folded
    dhw: Vec3                        # stored spatial shape
    fold: Vec3 = ONE                 # parity factor packed into the channels (ONE: plain layout)
    shift: Vec3 = (0, 0, 0)          # coarse (r, i) holds fine fold * i + r - shift
    fine_channels: int = 0           # channels of the MONAI tensor this buffer holds

    @property
    def folded(self) -> bool:
        return self.fold != ONE


@dataclass(frozen=True)
class Conv:
    name: str                        # the MONAI module this node's output equals (forward hook name)
    src: str
    weight: torch.Tensor             # fp32 [out.width or P * block, src.width, kd, kh, kw]
    bias: torch.Tensor               # fp32, one per conv output channel
    stride: Vec3
    padding: Vec3
    out: Buf
    kind: str = "conv"               # conv | up (sub-pixel transposed conv) | head (the network output)
    pad_input: Optional[Tuple[Tuple[int, int], ...]] = None   # zero padding (before, after) per axis, before the conv
    shuffle: Optional[Tuple[Vec3, int]] = None                # depth_to_space(factor, block) after the conv
    slope: Optional[float] = None    # leaky_relu negative slope; None: no activation
    add: Optional[str] = None        # buffer added after the activation
    real_macs: int = 0               # multiply-adds of the original MONAI layer


@dataclass(frozen=True)
class Cat:
    name: str
    a: str
    b: str
    out: Buf


Node = Union[Conv, Cat]


@dataclass
class Plan:
    roi: Vec3
    in_channels: int
    out_channels: int
    bufs: Dict[str, Buf]
    nodes: List[Node]
    output: str
    folds: Dict[str, bool] = field(default_factory=dict)

    # --- host side of the device contract -------------------------------------------------------------------------
    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Host fp32 [1, Cin, *roi] -> the real channels of the stored input [1, C', *dhw] (fold applied, no channel
        padding; tile_io.upload pads to 32 on the device)."""
        if tuple(x.shape[1:]) != (self.in_channels, *self.roi):
            raise ValueError(f"input {tuple(x.shape)}; the plan is built for [1, {self.in_channels}, *{self.roi}]")
        b = self.bufs["x"]
        x = x if x.dtype in (torch.float32, torch.float64) else x.float()
        return space_to_depth(x, b.fold, b.shift, b.dhw) if b.folded else x

    def read(self, name: str, stored: torch.Tensor) -> torch.Tensor:
        """A stored buffer [1, width, *dhw] (host layout) -> the MONAI tensor it holds, [1, C, *fine dhw] (fp32, or
        fp64 for an fp64 buffer)."""
        b = self.bufs[name]
        real = stored[:, list(b.positions)]
        real = real if real.dtype in (torch.float32, torch.float64) else real.float()
        return depth_to_space(real, b.fold, b.fine_channels) if b.folded else real

    def last_use(self) -> Dict[str, int]:
        """Buffer name -> index of the last node that reads it."""
        out = {}
        for i, n in enumerate(self.nodes):
            for src in ((n.a, n.b) if isinstance(n, Cat) else (n.src,) + ((n.add,) if n.add else ())):
                out[src] = i
        return out

    def macs(self) -> List[dict]:
        """Per conv node: the MONAI layer's multiply-adds and the ones conv3d does on stored (padded) channels."""
        rows = []
        for n in self.nodes:
            if isinstance(n, Conv):
                k = n.weight[0, 0].numel()
                out_vox = math.prod(self.bufs[n.name].dhw) // (math.prod(n.shuffle[0]) if n.shuffle else 1)
                rows.append({"name": n.name, "kind": n.kind, "real_macs": n.real_macs,
                             "device_macs": out_vox * n.weight.shape[0] * n.weight.shape[1] * k})
        return rows

    # --- the same node list in fp32 torch ---------------------------------------------------------------------------
    def stored_input(self, x: torch.Tensor) -> torch.Tensor:
        xin = self.prepare_input(x)
        return F.pad(xin, (0, 0, 0, 0, 0, 0, 0, self.bufs["x"].width - xin.shape[1]))

    def run_torch(self, x: torch.Tensor, keep: bool = False):
        """The node list on the host in the stored layout. Returns the logits [1, K, *roi], and with `keep` also the
        stored buffers {name: [1, width, *dhw]}."""
        bufs = {"x": self.stored_input(x)}
        for n in self.nodes:
            if isinstance(n, Cat):
                bufs[n.name] = torch.cat([bufs[n.a], bufs[n.b]], 1)
                continue
            s = bufs[n.src]
            if n.pad_input:
                s = F.pad(s, [v for pr in reversed(n.pad_input) for v in pr])
            y = F.conv3d(s, n.weight.to(s.dtype), n.bias.to(s.dtype), n.stride, n.padding)
            if n.shuffle:
                y = depth_to_space(y, *n.shuffle)
            if n.slope is not None:
                y = torch.where(y >= 0, y, y * n.slope)
            if n.add:
                y = y + bufs[n.add]
            bufs[n.name] = y
        logits = self.read(self.output, bufs[self.output])
        return (logits, bufs) if keep else logits


# ----------------------------------------------------------------------------------------------------------------------
# Pass 1: the module tree as abstract nodes (fine layout, real channels)

@dataclass
class _ConvSpec:
    name: str
    src: str
    conv: nn.Module                  # nn.Conv3d or nn.ConvTranspose3d
    bn: Optional[nn.Module]
    slope: Optional[float]
    add: Optional[str] = None


@dataclass
class _CatSpec:
    name: str
    a: str
    b: str


def _v3(v) -> Vec3:
    return tuple(int(i) for i in v) if isinstance(v, (tuple, list)) else (int(v),) * 3


def _slope(act: Optional[nn.Module]) -> Optional[float]:
    if act is None:
        return None
    if isinstance(act, nn.PReLU):
        if act.weight.numel() != 1:
            raise UnsupportedArchitecture(f"PReLU with {act.weight.numel()} parameters; only one is leaky_relu")
        return float(act.weight.detach().reshape(()))
    if isinstance(act, nn.ReLU):
        return 0.0
    if isinstance(act, nn.LeakyReLU):
        return float(act.negative_slope)
    raise UnsupportedArchitecture(f"activation {type(act).__name__}")


def _adn(adn: Optional[nn.Module], name: str):
    """MONAI ADN in order: an optional BatchNorm3d first, dropouts, then an optional activation."""
    if adn is None:
        return None, None
    bn, act = None, None
    for key, m in adn.named_children():
        if isinstance(m, nn.BatchNorm3d):
            if act is not None or bn is not None:
                raise UnsupportedArchitecture(f"{name}: BatchNorm after the activation cannot fold into the conv")
            if not m.track_running_stats or m.running_mean is None:
                raise UnsupportedArchitecture(f"{name}: BatchNorm without running statistics")
            bn = m
        elif isinstance(m, (nn.Dropout, nn.Dropout3d, nn.Identity)):
            continue
        elif isinstance(m, (nn.PReLU, nn.ReLU, nn.LeakyReLU)):
            if act is not None:
                raise UnsupportedArchitecture(f"{name}: two activations")
            act = m
        else:
            raise UnsupportedArchitecture(f"{name}.{key}: {type(m).__name__} is not supported (BatchNorm3d, Dropout, "
                                          "PReLU(1), ReLU, LeakyReLU are)")
    return bn, _slope(act)


class _Graph:
    def __init__(self):
        from monai.networks.blocks import Convolution, ResidualUnit
        from monai.networks.layers.simplelayers import SkipConnection
        self.Convolution, self.ResidualUnit, self.SkipConnection = Convolution, ResidualUnit, SkipConnection
        self.nodes: List[Union[_ConvSpec, _CatSpec]] = []

    def conv(self, m: nn.Module, name: str, src: str, add: Optional[str] = None, out: Optional[str] = None) -> str:
        if isinstance(m, self.Convolution):
            bn, slope = _adn(getattr(m, "adn", None), name)
            conv = m.conv
        elif isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
            bn, slope, conv = None, None, m
        else:
            raise UnsupportedArchitecture(f"{name}: {type(m).__name__} is not a 3D convolution")
        if not isinstance(conv, (nn.Conv3d, nn.ConvTranspose3d)):
            raise UnsupportedArchitecture(f"{name}: {type(conv).__name__}; only 3D networks are supported")
        if conv.groups != 1 or _v3(conv.dilation) != ONE or getattr(conv, "padding_mode", "zeros") != "zeros":
            raise UnsupportedArchitecture(f"{name}: groups, dilation and padding modes other than zeros")
        self.nodes.append(_ConvSpec(out or name, src, conv, bn, slope, add))
        return out or name

    def walk(self, m: nn.Module, name: str, src: str) -> str:
        if isinstance(m, self.Convolution):
            return self.conv(m, name, src)
        if isinstance(m, self.ResidualUnit):
            res = src if isinstance(m.residual, nn.Identity) else self.conv(m.residual, f"{name}.residual", src)
            units = list(m.conv.named_children())
            h = src
            for i, (key, u) in enumerate(units):
                last = i == len(units) - 1
                h = self.conv(u, f"{name}.conv.{key}", h, add=res if last else None, out=name if last else None)
            return h
        if isinstance(m, self.SkipConnection):
            if m.mode != "cat" or m.dim != 1:
                raise UnsupportedArchitecture(f"{name}: SkipConnection mode {m.mode!r} dim {m.dim}")
            y = self.walk(m.submodule, f"{name}.submodule", src)
            self.nodes.append(_CatSpec(name, src, y))
            return name
        if isinstance(m, nn.Sequential):
            for key, child in m.named_children():
                src = self.walk(child, f"{name}.{key}" if name else key, src)
            return src
        if isinstance(m, (nn.Identity, nn.Dropout, nn.Dropout3d)):
            return src
        raise UnsupportedArchitecture(f"{name}: {type(m).__name__}")


# ----------------------------------------------------------------------------------------------------------------------
# Pass 2: fold decisions, then concrete weights in the stored layout

def _folded_conv(conv: nn.Module, bn: Optional[nn.Module]):
    """The conv's weight and bias with BatchNorm folded in, float64. ConvTranspose weights are [Cin, Cout, ...]."""
    w = conv.weight.detach().double()
    transposed = isinstance(conv, nn.ConvTranspose3d)
    cout = w.shape[1] if transposed else w.shape[0]
    b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(cout, dtype=torch.float64)
    if bn is not None:
        scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
        w = w * (scale.reshape(1, -1, 1, 1, 1) if transposed else scale.reshape(-1, 1, 1, 1, 1))
        b = (b - bn.running_mean.detach().double()) * scale + bn.bias.detach().double()
    return w, b


def _scatter_in(w: torch.Tensor, src: Buf) -> torch.Tensor:
    """[Cout', Creal, k...] -> [Cout', src.width, k...] with input channel i at src.positions[i]."""
    if w.shape[1] != len(src.positions):
        raise UnsupportedArchitecture(f"weight reads {w.shape[1]} channels, the buffer holds {len(src.positions)}")
    out = w.new_zeros(w.shape[0], src.width, *w.shape[2:])
    out[:, list(src.positions)] = w
    return out


def _pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    return torch.cat([t, t.new_zeros(rows - t.shape[0], *t.shape[1:])]) if rows > t.shape[0] else t


def _out_dhw(dhw: Sequence[int], k: Sequence[int], s: Sequence[int], p: Sequence[int]) -> Vec3:
    return tuple((i + 2 * pp - kk) // ss + 1 for i, kk, ss, pp in zip(dhw, k, s, p))


def _front(c: int, dhw: Vec3, **kw) -> Buf:
    return Buf(pad32(c), tuple(range(c)), tuple(dhw), **kw)


def _real_macs(conv: nn.Module, fine_in: Vec3) -> Tuple[int, Vec3]:
    k, s, p = _v3(conv.kernel_size), _v3(conv.stride), _v3(conv.padding)
    if isinstance(conv, nn.ConvTranspose3d):
        op = _v3(conv.output_padding)
        out = tuple((i - 1) * ss - 2 * pp + kk + o for i, kk, ss, pp, o in zip(fine_in, k, s, p, op))
        return math.prod(fine_in) * conv.in_channels * conv.out_channels * math.prod(k), out
    out = _out_dhw(fine_in, k, s, p)
    return math.prod(out) * conv.in_channels * conv.out_channels * math.prod(k), out


def plan_unet(net: nn.Module, roi: Sequence[int], fold_input: bool = True, fold_output: bool = True,
              dtype: torch.dtype = torch.float32) -> Plan:
    """Plan of a MONAI UNet (or any tree of MONAI Convolution / ResidualUnit / SkipConnection / Sequential) at one
    tile shape `roi`. The module is read, never changed; it must be in eval mode. Weights are folded in float64 and
    stored as `dtype` (the device casts them to bf16; the host tests use float64 to check the algebra exactly)."""
    if net.training:
        raise ValueError("plan_unet reads BatchNorm running statistics: call net.eval() first")
    roi = _v3(roi)
    first = next(m for m in net.modules() if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)))
    cin = int(getattr(net, "in_channels", first.in_channels))
    g = _Graph()
    out_name = g.walk(getattr(net, "model", net), "model" if hasattr(net, "model") else "", "x")

    # fine shapes and channels of every buffer, to decide the folds
    fine = {"x": (roi, cin)}
    for n in g.nodes:
        if isinstance(n, _CatSpec):
            (da, ca), (db, cb) = fine[n.a], fine[n.b]
            if da != db:
                raise UnsupportedArchitecture(f"{n.name}: concat of {da} and {db}")
            fine[n.name] = (da, ca + cb)
        else:
            _, out = _real_macs(n.conv, fine[n.src][0])
            fine[n.name] = (out, n.conv.out_channels)
    readers: Dict[str, list] = {}
    for n in g.nodes:
        for s in ((n.a, n.b) if isinstance(n, _CatSpec) else (n.src,) + ((n.add,) if n.add else ())):
            readers.setdefault(s, []).append(n)

    # input fold: every reader of x is a stride-2 Conv3d with the same padding, and 8 * Cin fits one block
    in_readers = readers.get("x", [])
    pads = {_v3(n.conv.padding) for n in in_readers if isinstance(n, _ConvSpec)}
    do_in = (fold_input and cin <= FOLD_MAX_CHANNELS and in_readers and len(pads) == 1
             and all(isinstance(n, _ConvSpec) and isinstance(n.conv, nn.Conv3d) and n.add != "x"
                     and _v3(n.conv.stride) == (2, 2, 2) for n in in_readers)
             and all(r % 2 == 0 for r in roi))

    # output fold: the ConvTranspose3d at full resolution with few channels, and every buffer computed from it on the
    # way to the output is a stride-1 'same' Conv3d (or its residual add) with few channels
    folded_out: set = set()
    if fold_output:
        top = next((n for n in g.nodes if isinstance(n, _ConvSpec) and isinstance(n.conv, nn.ConvTranspose3d)
                    and fine[n.name][0] == roi and _v3(n.conv.stride) == (2, 2, 2)
                    and n.conv.out_channels <= FOLD_MAX_CHANNELS), None)
        if top is not None:
            cand, ok = {top.name}, True
            for n in g.nodes[g.nodes.index(top) + 1:]:
                ins = (n.a, n.b) if isinstance(n, _CatSpec) else (n.src,) + ((n.add,) if n.add else ())
                if not any(i in cand for i in ins):
                    continue
                k, s, p = (_v3(n.conv.kernel_size), _v3(n.conv.stride), _v3(n.conv.padding)) \
                    if isinstance(n, _ConvSpec) else (None, None, None)
                if (isinstance(n, _ConvSpec) and isinstance(n.conv, nn.Conv3d) and s == ONE
                        and all(kk % 2 == 1 and pp == kk // 2 for kk, pp in zip(k, p))
                        and n.conv.out_channels <= FOLD_MAX_CHANNELS and n.src in cand
                        and (n.add is None or n.add in cand)):
                    cand.add(n.name)
                else:
                    ok = False
                    break
            if ok and out_name in cand:
                folded_out = cand

    two = (2, 2, 2)
    if do_in:
        p = pads.pop()
        k_max = max(_v3(n.conv.kernel_size)[0] for n in in_readers)
        size = tuple(o + (k - 1) // 2 for o, k in zip(_out_dhw(roi, _v3(k_max), two, p), _v3(k_max)))
        bufs = {"x": Buf(ALIGN, tuple(range(8 * cin)), size, two, p, cin)}
    else:
        bufs = {"x": _front(cin, roi, fine_channels=cin)}

    nodes: List[Node] = []
    for n in g.nodes:
        if isinstance(n, _CatSpec):
            a, b = bufs[n.a], bufs[n.b]
            if a.folded or b.folded or a.dhw != b.dhw:
                raise UnsupportedArchitecture(f"{n.name}: concat of folded or mismatched buffers")
            out = Buf(a.width + b.width, a.positions + tuple(a.width + q for q in b.positions), a.dhw,
                      fine_channels=a.fine_channels + b.fine_channels)
            bufs[n.name] = out
            nodes.append(Cat(n.name, n.a, n.b, out))
            continue
        src = bufs[n.src]
        conv = n.conv
        real, fine_out = _real_macs(conv, fine[n.src][0])
        w, b = _folded_conv(conv, n.bn)
        cout = conv.out_channels
        k, s, p = _v3(conv.kernel_size), _v3(conv.stride), _v3(conv.padding)
        kind = "head" if n.name == out_name else "conv"
        extra = {}
        if isinstance(conv, nn.ConvTranspose3d):
            kind = "up" if kind == "conv" else kind
            if src.folded:
                raise UnsupportedArchitecture(f"{n.name}: transposed conv on a folded buffer")
            ws, in_pads = subpixel_weight(w, s, p, _v3(conv.output_padding))
            n_par = math.prod(s)
            ws = ws.reshape(n_par, cout, *ws.shape[1:])
            in_dhw = tuple(d + lo + hi for d, (lo, hi) in zip(src.dhw, in_pads))
            conv_dhw = _out_dhw(in_dhw, ws.shape[3:], ONE, (0, 0, 0))
            if n.name in folded_out:
                wt = _pad_rows(ws.reshape(n_par * cout, *ws.shape[2:]), pad32(n_par * cout))
                bt = _pad_rows(b.repeat(n_par), pad32(n_par * cout))
                out = Buf(pad32(n_par * cout), tuple(range(n_par * cout)), conv_dhw, s, (0, 0, 0), cout)
            else:
                block = pad32(cout)
                wt = torch.cat([ws, ws.new_zeros(n_par, block - cout, *ws.shape[2:])], 1).reshape(
                    n_par * block, *ws.shape[2:])
                bt = torch.cat([b.reshape(1, -1).expand(n_par, -1), b.new_zeros(n_par, block - cout)], 1).reshape(-1)
                out = _front(cout, tuple(d * f for d, f in zip(conv_dhw, s)), fine_channels=cout)
                extra["shuffle"] = (s, block)
            extra["pad_input"] = in_pads
            stride, padding = ONE, (0, 0, 0)
        elif src.folded and n.src == "x":
            ws, _ = s2d_strided_weight(w, s, p)
            wt, bt = _pad_rows(ws, pad32(cout)), _pad_rows(b, pad32(cout))
            stride, padding = ONE, (0, 0, 0)
            out = _front(cout, _out_dhw(src.dhw, ws.shape[2:], ONE, (0, 0, 0)), fine_channels=cout)
        elif src.folded:
            if n.name not in folded_out:
                raise UnsupportedArchitecture(f"{n.name}: plain conv on a folded buffer")
            ws, cp = s2d_weight(w, src.fold, p)
            n_par = math.prod(src.fold)
            wt, bt = _pad_rows(ws, pad32(n_par * cout)), _pad_rows(b.repeat(n_par), pad32(n_par * cout))
            stride, padding = ONE, cp
            out = Buf(pad32(n_par * cout), tuple(range(n_par * cout)), src.dhw, src.fold, (0, 0, 0), cout)
        else:
            wt, bt = _pad_rows(w, pad32(cout)), _pad_rows(b, pad32(cout))
            stride, padding = s, p
            out = _front(cout, _out_dhw(src.dhw, k, s, p), fine_channels=cout)
        if n.add is not None and (bufs[n.add].width, bufs[n.add].positions, bufs[n.add].dhw, bufs[n.add].fold) != (
                out.width, out.positions, out.dhw, out.fold):
            raise UnsupportedArchitecture(f"{n.name}: residual {n.add} has another stored layout")
        expect = tuple(d // f for d, f in zip(fine_out, out.fold))
        if out.dhw != expect:
            raise AssertionError(f"{n.name}: stored shape {out.dhw}, expected {expect}")
        bufs[n.name] = out
        nodes.append(Conv(n.name, n.src, _scatter_in(wt, src).to(dtype).contiguous(), bt.to(dtype).contiguous(), stride,
                          padding, out, kind, slope=n.slope, add=n.add, real_macs=real, **extra))
    out_ch = fine[out_name][1]
    return Plan(roi, cin, out_ch, bufs, nodes, out_name, {"input": bool(do_in), "output": bool(folded_out)})

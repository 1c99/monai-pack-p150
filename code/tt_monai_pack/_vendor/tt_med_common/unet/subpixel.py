"""Exact rewrites that run transposed and few-channel 3D convolutions as ordinary conv3d (torch only, no ttnn).

conv3d on the p150 reads and writes channels in blocks of 32. A layer with C < 32 real channels pays for 32, and
ConvTranspose3d with kernel != stride is not in TTNN at 18b718f8. Both problems have the same fix: move the parity
of the voxel index into the channel dimension. Two tensors are then the same numbers:

    fine   [C, s*D, s*H, s*W]       value at (c, s*i + r)
    coarse [P*C, D, H, W]           value at ((r, c), i),   P = sd * sh * sw parities r = (rd, rh, rw)

The channel order of the coarse tensor is always (rd, rh, rw, c), the order `ops.upsample_weight_as_conv1x1` and the
engine's shuffle use. Every function below builds the weight of one ordinary conv3d (stride 1 on the coarse grid)
that gives exactly the output of the original layer in one of these layouts:

- `subpixel_weight`: ConvTranspose3d whose output is exactly s x its input (MONAI UNet up-sampling, k3 s2 p1 op1).
  Output s*i + r only sees inputs i + j for a few offsets j, so all P parities are one conv with a K^3 kernel
  (K = 2 for k3 s2) and P * Cout outputs, on the input padded by the offset range. Its output is coarse.
- `s2d_weight`: a stride-1 'same' conv applied to a coarse tensor, giving a coarse tensor. A 2-channel 3x3x3 conv at
  96^3 becomes a 16-channel 3x3x3 conv at 48^3: one 32-channel block instead of 32 x 32, 1/8 of the padded work.
- `s2d_strided_weight` with `space_to_depth(shift=padding)`: a stride-s conv on a fine input with few channels,
  as a conv on the coarse input. The 1-channel 96^3 network input goes to the card as 8 channels at 49^3.

All three are exact in exact arithmetic; the host tests compare them with torch in float64.
"""
from __future__ import annotations

from itertools import product
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

Vec3 = Tuple[int, int, int]


def _parities(factor: Sequence[int]):
    return list(product(*[range(s) for s in factor]))


def _transposed_offsets(k: int, s: int, p: int):
    """For each parity r: the (offset j, tap t) pairs with output s*i + r reading input i + j through tap t."""
    per_r = [[((r + p - t) // s, t) for t in range(k) if (r + p - t) % s == 0] for r in range(s)]
    js = [j for pairs in per_r for j, _ in pairs]
    return per_r, min(js), max(js)


def subpixel_weight(weight: torch.Tensor, stride: Sequence[int], padding: Sequence[int],
                    output_padding: Sequence[int]) -> Tuple[torch.Tensor, Tuple[Tuple[int, int], ...]]:
    """ConvTranspose3d weight [Cin, Cout, kd, kh, kw] -> (conv3d weight [P * Cout, Cin, Kd, Kh, Kw], per-axis input
    padding (before, after)). Refuses a configuration whose output is not exactly stride x input."""
    cin, cout = weight.shape[:2]
    axes = []
    for k, s, p, op in zip(weight.shape[2:], stride, padding, output_padding):
        if k - 2 * p + op != s:
            raise ValueError(f"kernel {k}, stride {s}, padding {p}, output_padding {op}: output is not {s} x input")
        axes.append(_transposed_offsets(k, s, p))
    big_k = [hi - lo + 1 for _, lo, hi in axes]
    pars = _parities(stride)
    w = weight.new_zeros(len(pars), cout, cin, *big_k)
    for idx, rs in enumerate(pars):
        for (jd, td), (jh, th), (jw, tw) in product(*[axes[a][0][r] for a, r in enumerate(rs)]):
            w[idx, :, :, jd - axes[0][1], jh - axes[1][1], jw - axes[2][1]] = weight[:, :, td, th, tw].t()
    pads = tuple((-lo, hi) for _, lo, hi in axes)
    return w.reshape(len(pars) * cout, cin, *big_k).contiguous(), pads


def depth_to_space(y: torch.Tensor, factor: Sequence[int], channels: int) -> torch.Tensor:
    """Coarse [N, P * C, D, H, W] (channel order (rd, rh, rw, c)) -> fine [N, C, sd * D, sh * H, sw * W]."""
    n, _, d, h, w = y.shape
    sd, sh, sw = factor
    y = y[:, :sd * sh * sw * channels].reshape(n, sd, sh, sw, channels, d, h, w)
    return y.permute(0, 4, 5, 1, 6, 2, 7, 3).reshape(n, channels, d * sd, h * sh, w * sw)


def space_to_depth(x: torch.Tensor, factor: Sequence[int], shift: Sequence[int] = (0, 0, 0),
                   size: Optional[Sequence[int]] = None) -> torch.Tensor:
    """Fine [N, C, D, H, W] -> coarse [N, P * C, D', H', W'] where coarse (r, i) holds fine s * i + r - shift (zero
    outside the input). D' = `size`, or the smallest that covers the input."""
    n, c = x.shape[:2]
    if size is None:
        size = [-(-(dim + sh) // s) for dim, s, sh in zip(x.shape[2:], factor, shift)]
    pad = []
    for dim, s, sh, out in reversed(list(zip(x.shape[2:], factor, shift, size))):
        after = s * out - sh - dim
        if after < 0:
            raise ValueError(f"coarse size {out} with factor {s} and shift {sh} does not cover {dim}")
        pad += [sh, after]
    xp = F.pad(x, pad)
    (sd, sh_, sw), (d, h, w) = factor, size
    xp = xp.reshape(n, c, d, sd, h, sh_, w, sw)
    return xp.permute(0, 3, 5, 7, 1, 2, 4, 6).reshape(n, sd * sh_ * sw * c, d, h, w)


def _strided_taps(k: int, s: int, p: int):
    """Tap t of a stride-s conv on fine input shifted by p reads coarse offset t // s, parity t % s."""
    return [(t // s, t % s) for t in range(k)]


def s2d_strided_weight(weight: torch.Tensor, stride: Sequence[int], padding: Sequence[int]):
    """Conv3d weight [Cout, Cin, kd, kh, kw] with stride s (per axis) and padding p -> (weight [Cout, P * Cin, Kd, Kh,
    Kw] of a stride-1, padding-0 conv on `space_to_depth(x, s, shift=p)`, shift p). Output (o) of the original conv
    reads fine s * o + t - p = s * (o + t // s) + (t % s) - p, which is coarse offset t // s at parity t % s."""
    cout, cin = weight.shape[:2]
    taps = [_strided_taps(k, s, p) for k, s, p in zip(weight.shape[2:], stride, padding)]
    big_k = [max(j for j, _ in ax) + 1 for ax in taps]
    pars = _parities(stride)
    w = weight.new_zeros(cout, len(pars), cin, *big_k)
    for td, th, tw in product(*[range(k) for k in weight.shape[2:]]):
        (jd, qd), (jh, qh), (jw, qw) = taps[0][td], taps[1][th], taps[2][tw]
        w[:, pars.index((qd, qh, qw)), :, jd, jh, jw] = weight[:, :, td, th, tw]
    return w.reshape(cout, len(pars) * cin, *big_k).contiguous(), tuple(int(p) for p in padding)


def s2d_weight(weight: torch.Tensor, factor: Sequence[int], padding: Sequence[int]):
    """Stride-1 conv3d weight [Cout, Cin, k, k, k] with padding p -> (weight [P * Cout, P * Cin, K, K, K], coarse
    padding) of the same conv on coarse tensors (`depth_to_space` layout, no shift). Fine output s * i + ro reads fine
    s * i + ro + t - p = s * (i + j) + ri with j = (ro + t - p) // s. Refuses a kernel whose coarse offsets are not
    symmetric (an even kernel, or padding != k // 2)."""
    cout, cin = weight.shape[:2]
    pars = _parities(factor)
    axes = []
    for k, s, p in zip(weight.shape[2:], factor, padding):
        js = [(r + t - p) // s for r in range(s) for t in range(k)]
        lo, hi = min(js), max(js)
        if -lo != hi:
            raise ValueError(f"kernel {k}, padding {p}, factor {s}: coarse offsets {lo}..{hi} are not symmetric")
        axes.append(hi)
    big_k = [2 * h + 1 for h in axes]
    w = weight.new_zeros(len(pars), cout, len(pars), cin, *big_k)
    for oi, ro in enumerate(pars):
        for td, th, tw in product(*[range(k) for k in weight.shape[2:]]):
            src = []
            for a, (r, t) in enumerate(zip(ro, (td, th, tw))):
                v = r + t - padding[a]
                src.append((v // factor[a] + axes[a], v % factor[a]))
            (jd, qd), (jh, qh), (jw, qw) = src
            w[oi, :, pars.index((qd, qh, qw)), :, jd, jh, jw] = weight[:, :, td, th, tw]
    return w.reshape(len(pars) * cout, len(pars) * cin, *big_k).contiguous(), tuple(axes)


def conv_transpose3d_subpixel(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
                              stride: Sequence[int], padding: Sequence[int],
                              output_padding: Sequence[int]) -> torch.Tensor:
    """F.conv_transpose3d(x, weight, bias, stride, padding, output_padding) as pad + conv3d + depth_to_space."""
    w, pads = subpixel_weight(weight, stride, padding, output_padding)
    xp = F.pad(x, [v for pr in reversed(pads) for v in pr])
    y = depth_to_space(F.conv3d(xp, w), stride, weight.shape[1])
    return y if bias is None else y + bias.reshape(1, -1, 1, 1, 1)

"""A MONAI UNet plan (`monai_plan.plan_unet`) on the card: `TtMonaiUNet(plan, device, profile)`.

Every Conv node is one `ops.Conv` (ttnn.experimental.conv3d, bf16 weights and activations, channels-last [1, D, H, W,
C] row-major in DRAM, the profile's fidelity with fp32 accumulation). Around it, in this order and only when the node
asks: `ttnn.pad` of the input (sub-pixel transposed conv), the engine's depth-to-space shuffle, `ttnn.leaky_relu`,
`ttnn.add` of the residual. Cat nodes are `ttnn.concat` on the channel axis. All of these run on row-major tensors, so
no layout conversion sits between layers. A buffer is freed after its last reader.

The host does only what the plan defines as host work: the input fold before upload and the final depth-to-space
after download (both pure data movement, `Plan.prepare_input` / `Plan.read`).
"""
from __future__ import annotations

import time
from typing import Dict, Union

import torch
import ttnn

from . import ops, tile_io, trace
from .monai_plan import Cat, Conv, Plan
from .profiles import PROFILES, Profile


def _then_free(old, new):
    """`new`, after freeing `old` (an op's input that nothing else reads; device frees run in queue order)."""
    ttnn.deallocate(old)
    return new


def _fidelity(node: Conv, profile: Profile) -> str:
    return {"up": profile.upsample_fidelity, "head": profile.head_fidelity}.get(node.kind, profile.conv_fidelity)


class TtMonaiUNet:
    def __init__(self, plan: Plan, device, profile: Union[str, Profile] = "accurate"):
        trace.release()
        self.plan, self.device = plan, device
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        self.convs = {n.name: ops.Conv(device, n.weight, n.bias, n.stride, n.padding, _fidelity(n, self.profile),
                                       self.profile) for n in plan.nodes if isinstance(n, Conv)}
        self._last = plan.last_use()
        out = plan.bufs[plan.output]
        if out.positions != tuple(range(len(out.positions))):
            raise ValueError("the output buffer's real channels must sit at the front")
        self.num_classes = plan.out_channels
        self.stage_seconds: Dict[str, float] = {}

    def forward_device(self, x, keep_stages: bool = False) -> Dict[str, object]:
        """x: device [1, *dhw, pad32(C)] (the plan's stored input). Returns {buffer: device tensor}: every buffer with
        `keep_stages` (and its time, synchronized, in `stage_seconds`), else only the output."""
        bufs = {"x": x}
        self.stage_seconds = {}
        t0 = time.perf_counter()
        for i, n in enumerate(self.plan.nodes):
            if isinstance(n, Cat):
                y = ops.concat_channels(bufs[n.a], bufs[n.b])
            else:
                src = bufs[n.src]
                if n.pad_input:
                    src = ttnn.pad(src, [(0, 0), *n.pad_input, (0, 0)], 0.0)
                y = self.convs[n.name](src)
                if n.pad_input:
                    ttnn.deallocate(src)
                if n.shuffle:
                    y = _then_free(y, ops.depth_to_space(y, *n.shuffle))
                if n.slope is not None:
                    y = _then_free(y, ttnn.leaky_relu(y, negative_slope=n.slope, memory_config=ttnn.DRAM_MEMORY_CONFIG))
                if n.add:
                    y = _then_free(y, ttnn.add(y, bufs[n.add], memory_config=ttnn.DRAM_MEMORY_CONFIG))
            bufs[n.name] = y
            if keep_stages:
                ttnn.synchronize_device(self.device)
                self.stage_seconds[n.name] = time.perf_counter() - t0
                t0 = time.perf_counter()
            else:
                for name in {n.a, n.b} if isinstance(n, Cat) else {n.src, n.add} - {None}:
                    if name != "x" and self._last.get(name) == i:
                        ttnn.deallocate(bufs.pop(name))
        return bufs if keep_stages else {self.plan.output: bufs[self.plan.output]}

    def upload(self, x: torch.Tensor):
        """Host fp32 [1, Cin, *roi] -> the stored input on the device (fold on the host, channel padding on the card)."""
        return tile_io.upload(self.plan.prepare_input(x), self.device)

    def stages(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Host fp32 [1, Cin, *roi] -> {MONAI module name: the device value of that module's output, host fp32, in
        MONAI's own layout}. For op-by-op comparison with forward hooks on the CPU module."""
        trace.release()
        x_dev = self.upload(x)
        dev = self.forward_device(x_dev, keep_stages=True)
        out = {}
        for name, t in dev.items():
            if name == "x":
                continue
            host = ttnn.to_torch(t).float().permute(0, 4, 1, 2, 3)
            out[name] = self.plan.read(name, host)
            ttnn.deallocate(t)
        ttnn.deallocate(x_dev)
        return out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The tile forward: host fp32 [1, Cin, *roi] -> host fp32 logits [1, K, *roi]."""
        trace.release()
        x_dev = self.upload(x)
        try:
            y = self.forward_device(x_dev)[self.plan.output]
        finally:
            ttnn.deallocate(x_dev)
        out = self.plan.bufs[self.plan.output]
        try:
            stored = tile_io.download(y, len(out.positions))
        finally:
            ttnn.deallocate(y)
        return self.plan.read(self.plan.output, stored)   # front-packed: stored channel i is real channel i

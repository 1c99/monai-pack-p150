"""Shared code of the tt-med p150 ports: device open and dispatch, trace capture and replay, metrics, gates with the
never-loosen rule, server hardening, bench timing, one ViT / DINOv2 block and its host weight layout, the fused InstanceNorm kernel, and
MONAI's UNet on the UNet engine's ops (`unet.monai_plan`, `unet.monai_net`).

Ports carry a pinned copy under `<package>/_vendor/tt_med_common/` (see `tools/vendor.py`); this package uses only
relative imports so that copy works under any parent package."""

__version__ = "0.6.0"

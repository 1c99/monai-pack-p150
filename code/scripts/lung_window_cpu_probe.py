"""CPU-only memory/time probe of the RetinaNet at the bundle's 512 x 512 x 192 window (development case)."""
import resource
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "code"))
sys.path.insert(0, str(Path.cwd() / "code" / "scripts"))
from tt_monai_pack import bundle  # noqa: E402
import bench  # noqa: E402

net = bundle.load_network(bundle.LUNG)
x = bench.lung_window_input(sys.argv[1])
print("input", tuple(x.shape), "rss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
t = time.perf_counter()
with torch.inference_mode():
    y = net(x)
print("cpu fp32 forward s", time.perf_counter() - t, "max rss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
      "threads", torch.get_num_threads(), flush=True)

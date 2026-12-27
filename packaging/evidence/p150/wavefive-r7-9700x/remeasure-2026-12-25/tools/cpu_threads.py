"""CPU fp32 reference at 8 and 16 torch threads in torch's default environment (the PC's AVX-512), to check that the
"torch defaults" CPU row of the speed re-measure (2026-12-25) is not an untuned one. One warm-up, then 5 passes each.

    python -P cpu_threads.py nv <weights> <dev cache dir> <out.json>
    python -P cpu_threads.py monai swin|lung <repo>/code/scripts <out.json>
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch


def load_nv(weights, cache):
    from tt_nvseg import reference

    net = reference.build(weights)
    win = torch.load(Path(cache) / "spleen_3.input.pt", weights_only=False)["window"]
    win = win.as_tensor() if hasattr(win, "as_tensor") else win
    return lambda: reference.auto_logits(net, win)


def load_monai(g, scripts):
    sys.path.insert(0, scripts)
    sys.path.insert(0, str(Path(scripts).parent))
    import make_refs
    from tt_monai_pack import bundle

    net = bundle.load_network(make_refs.NAMES[g])
    _, x = make_refs.inputs(g, "gate")[0]

    def fn():
        with torch.inference_mode():
            net(x)

    return fn


def main():
    port, a, b, out = sys.argv[1:5]
    fn = load_nv(a, b) if port == "nv" else load_monai(a, b)
    res = {"port": port, "cpu_capability": torch.backends.cpu.get_cpu_capability(),
           "env_threads": os.environ.get("OMP_NUM_THREADS"), "threads": {}}
    for n in (8, 16):
        torch.set_num_threads(n)
        fn()
        s, load = [], []
        for _ in range(5):
            load.append(round(os.getloadavg()[0], 2))
            t = time.perf_counter()
            fn()
            s.append(round(time.perf_counter() - t, 4))
        res["threads"][str(n)] = {"median_s": statistics.median(s), "min_s": min(s), "max_s": max(s), "all_s": s,
                                  "load1": load}
        print(n, res["threads"][str(n)], flush=True)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()

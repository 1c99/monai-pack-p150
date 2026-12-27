"""Tables of the 2026-12-25 speed re-measure, computed from the raw files of one port's evidence folder.

    python3 summarize.py blocks <folder>                     per-block context: time, load, card clock, other cores
    python3 summarize.py nv|monai|ubm|mimicnow <folder>      the port's speed numbers (median, min, max, ratio)
"""
import json
import statistics as st
import sys
from pathlib import Path


def mmr(xs, scale=1.0, nd=3):
    """'median (min-max, n)' of a list."""
    f = lambda v: f"{v * scale:.{nd}f}"  # noqa: E731
    return f"{f(st.median(xs))} ({f(min(xs))}-{f(max(xs))}, n={len(xs)})"


def load(p):
    return json.loads(Path(p).read_text())


def blocks(d):
    print("| block | start (KST) | s | rc | load1 before -> after | AICLK before/max/after MHz | "
          "other cores mean / p90 | world-bf16 |")
    print("|---|---|---|---|---|---|---|---|")
    for m in sorted((load(p) for p in Path(d).rglob("*.meta.json")), key=lambda m: m["before"]["at"]):
        b, a, t = m["before"], m["after"], m["telemetry"]
        other = "not recorded" if t.get("other_cores_mean") is None else f"{t['other_cores_mean']} / {t['other_cores_p90']}"
        w = b["world_bf16"]
        cores = ", ".join(f"{p['cores_busy']} core, {p['rss_mb']} MB" for p in w["processes"])
        print(f"| {m['tag']} | {b['at'][11:19]} | {m['seconds']} | {m['rc']} | {b['loadavg'][0]} -> {a['loadavg'][0]} | "
              f"{b['aiclk_mhz']}/{t['aiclk_max_mhz']}/{a['aiclk_mhz']} | {other} | {w['unit']} ({cores}) |")


def nv(d):
    d = Path(d)
    for name in ("canonical", "default"):
        r = load(d / f"bench_{name}.json")
        dv, cp, fw = (r[k]["all"] for k in ("window_device_host_to_host_s", "window_cpu_fp32_s", "device_forward_s"))
        print(f"window {name} (CPU {r['cpu_capability']}, {r['torch_threads']} threads): device h2h {mmr(dv)} s; "
              f"CPU {mmr(cp)} s; device forward {mmr(fw)} s; ratio h2h {st.median(cp) / st.median(dv):.2f}x; "
              f"ratio forward only {st.median(cp) / st.median(fw):.2f}x")
    for side, pat in (("device", "volume_device_r*.json"), ("cpu canonical", "volume_cpu_canonical_r*.json"),
                      ("cpu default", "volume_cpu_default_r*.json")):
        runs = [load(p) for p in sorted(d.glob(pat)) if not p.name.endswith("meta.json")]
        if not runs:
            continue
        print(f"volumes {side}, {len(runs)} runs:")
        for case in runs[0]["cases"]:
            c = [r["cases"][case] for r in runs]
            extra = ""
            if side == "device":
                extra = f"; equal to the M3 device run in {sum(x['equal_to_m3_device_run'] for x in c)}/{len(c)}"
            else:
                extra = f"; equal to the M3 fp32 reference in {sum(x['equal_to_m3_fp32_ref'] for x in c)}/{len(c)}"
            print(f"  {case}: {mmr([x['seconds'] for x in c], nd=2)} s; finite {all(x['finite'] for x in c)}; "
                  f"label agreement vs fp32 {min(x['agreement_with_m3_fp32_ref'] for x in c):.6f}{extra}")
    dev = [load(p) for p in sorted(d.glob("volume_device_r[0-9].json"))]
    cpu = [load(p) for p in sorted(d.glob("volume_cpu_canonical_r[0-9].json"))]
    if dev and cpu:
        for case in dev[0]["cases"]:
            x = st.median(r["cases"][case]["seconds"] for r in cpu)
            y = st.median(r["cases"][case]["seconds"] for r in dev)
            print(f"  ratio {case}: {x / y:.2f}x")
    for p in ("window_check.json", "threads_nv.json"):
        if (d / p).exists():
            print(p, json.dumps(load(d / p)))


def monai(d):
    d = Path(d)
    for what in ("swin_tile", "lung_crop"):
        for name in ("canonical", "plain"):
            r = load(d / f"bench_{what}_{name}.json")
            h, c, f = r["host_to_host_s"], r["cpu_fp32_s"], r["device_forward_s"]
            print(f"{what} {name} [{r['cpu_label'][:14]}]: device forward {mmr(f, 1e3, 1)} ms; h2h {mmr(h, 1e3, 1)} ms; "
                  f"CPU {mmr(c, 1.0, 3)} s; ratio h2h {st.median(c) / st.median(h):.1f}x; forward "
                  f"{st.median(c) / st.median(f):.1f}x; load {min(r['loadavg']):.2f}-{max(r['loadavg']):.2f}; "
                  f"profile {r['profile']}; sample {r['sample']} {r['shape']}")
    for p in sorted(d.glob("check_*.json")) + sorted(d.glob("threads_*.json")):
        if not p.name.endswith("meta.json"):
            print(p.name, json.dumps(load(p)))


def ubm(d):
    d = Path(d)
    cpu = [load(p) for p in sorted((d / "speed").glob("cpu_r[0-9].json"))]
    for key in cpu[0]["samples"]:
        per_round = [st.median(s["ms"] for s in r["samples"][key]) for r in cpu]
        everything = [s["ms"] for r in cpu for s in r["samples"][key]]
        print(f"cpu canonical {key}: all passes {mmr(everything, nd=1)} ms; per-round medians "
              f"{[round(x, 1) for x in per_round]}")
    for prof in ("accurate", "fast"):
        dev = [load(p) for p in sorted((d / "speed").glob(f"device_r[0-9]_{prof}.json"))]
        for part, key in (("e2e_b1", "8s"), ("e2e_stream_b1", "8s"), ("device_only", "8s_b1"), ("e2e_b1", "2s"),
                          ("e2e_stream_b1", "2s"), ("device_only", "2s_b1")):
            v = [r[part][key]["p50_ms"] if part == "device_only" else r[part][key]["total"]["p50_ms"] for r in dev]
            c = st.median(s["ms"] for r in cpu for s in r["samples"][key[:2] + "_b1_8t"])
            print(f"device {prof} {part}/{key}: per-round p50 {mmr(v, nd=2)} ms; CPU canonical 8t / device "
                  f"{c / st.median(v):.1f}x")
    default = [load(p) for p in sorted(d.glob("cpu_default_r[0-9].json"))]
    if default:
        for key in default[0]["samples"]:
            everything = [s["ms"] for r in default for s in r["samples"][key]]
            print(f"cpu default {key} [{default[0]['host']['aten_cpu_capability']}]: {mmr(everything, nd=1)} ms")
    for p in sorted(d.glob("check_*.json")):
        if not p.name.endswith("meta.json"):
            print(p.name, json.dumps(load(p)))


def mimicnow(d):
    for p in sorted(Path(d).glob("bench_*.json")):
        if p.name.endswith(".meta.json"):
            continue
        r = load(p)
        rounds = r["rounds"]
        print(f"== {p.name}: commit {r['commit']} dirty {r['code_dirty']}; {r['host']['aten_cpu_capability']}, "
              f"rounds {len(rounds)}, steps {r['args']['steps']}, cpu threads {r['args']['cpu_threads']}")
        for mode in [k for k in rounds[0]["s1"] if not k.endswith("_idle_share")]:
            med = [x["s1"][mode]["median_ms"] for x in rounds]
            line = f"  S1 {mode}: {mmr(med)} ms; p99 median {st.median(x['s1'][mode]['p99_ms'] for x in rounds):.3f}"
            if mode.startswith("device"):
                line += f"; replay only {st.median(x['s1'][mode]['replay_only']['p50_ms'] for x in rounds):.3f} ms"
            print(line)
        for w in rounds[0]["s2"]:
            for mode in rounds[0]["s2"][w]:
                rs = [x["s2"][w][mode] for x in rounds]
                med = lambda k: st.median(y[k]["median_ms"] for y in rs)  # noqa: E731
                print(f"  S2 W={w} {mode}: step {mmr([y['step']['median_ms'] for y in rs], nd=1)} ms = policy "
                      f"{med('policy_call'):.1f} + wm {med('wm_net_call'):.1f} + host {med('host_rest'):.1f}; "
                      f"finite {all(y['final_state_finite'] for y in rs)}; sanity {rs[0]['sanity']}; idle "
                      f"{[y['idle_share'] for y in rs]}")


if __name__ == "__main__":
    {"blocks": blocks, "nv": nv, "monai": monai, "ubm": ubm, "mimicnow": mimicnow}[sys.argv[1]](sys.argv[2])

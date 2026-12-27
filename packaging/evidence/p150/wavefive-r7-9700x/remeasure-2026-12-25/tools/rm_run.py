#!/usr/bin/env python3
"""rm_run.py: one measured block under the shared-machine rules, with its context recorded.

    python3 -I rm_run.py <outdir> <tag> card|cpu <MemoryMax MB> <timeout s> -- <cmd...>

card: flock -n ~/.p150.lock. A cap above 12000 MB also takes flock -n ~/.ram.lock first (ram, then card).
Exit 75 = a lock was busy and nothing ran. With RM_WAIT_QUIET=<s> set, first wait for other work to stay under 1 core
(world-bf16 not counted); exit 76 = it did not within <s> seconds, nothing ran. The command runs in a systemd user scope with the memory cap, no swap,
nice 10 and a timeout, from an empty working directory (tt-metal looks for kernel files there first).
Writes <tag>.log (stdout and stderr), <tag>.tel.csv (AICLK, core power, temperature, load every 0.5 s) and
<tag>.meta.json (command, exit status, context before and after, sha256 of the log and the telemetry)."""
import glob
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

SYS = "/sys/class/tenstorrent/tenstorrent!0"
HOME = os.path.expanduser("~")


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def sh(*argv):
    p = subprocess.run(argv, capture_output=True, text=True)
    return p.stdout.strip()


def world():
    """State of the world-bf16 job (read only): unit state, its worker's CPU use over 1 s and resident size."""
    state = sh("systemctl", "--user", "is-active", "world-bf16")
    pids = sh("pgrep", "-f", "[w]orld_check\\.py").split()
    hz = os.sysconf("SC_CLK_TCK")

    def ticks(pid):
        f = read(f"/proc/{pid}/stat").rsplit(")", 1)[-1].split()
        return int(f[11]) + int(f[12]) if f else None

    before = {p: ticks(p) for p in pids}
    time.sleep(1.0)
    procs = []
    for p in pids:
        a, b = before[p], ticks(p)
        if a is None or b is None:
            continue
        rss = [l.split()[1] for l in read(f"/proc/{p}/status").splitlines() if l.startswith("VmRSS")]
        procs.append({"pid": int(p), "cores_busy": round((b - a) / hz, 2), "rss_mb": int(rss[0]) // 1024 if rss else None})
    return {"unit": state, "processes": procs}


def snapshot():
    st = os.statvfs("/")
    mem = dict(l.split(":", 1) for l in read("/proc/meminfo").splitlines())
    return {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "loadavg": [round(x, 2) for x in os.getloadavg()],
            "world_bf16": world(), "aiclk_mhz": int(read(f"{SYS}/tt_aiclk") or 0),
            "disk_free_gb": st.f_bavail * st.f_frsize // 2**30,
            "mem_available_mb": int(mem["MemAvailable"].split()[0]) // 1024,
            "card_holders": sh("fuser", "/dev/tenstorrent/0").split()}


def cpu_ticks():
    """(busy ticks of the whole PC, {pid: (ppid, ticks)}) from /proc."""
    v = [int(x) for x in read("/proc/stat").splitlines()[0].split()[1:9]]
    procs = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            f = read(f"/proc/{d}/stat").rsplit(")", 1)[-1].split()
            if f:
                procs[int(d)] = (int(f[1]), int(f[11]) + int(f[12]))
    return sum(v) - v[3] - v[4], procs


def descendants(procs, root):
    own = {root}
    grown = True
    while grown:
        more = {p for p, (pp, _) in procs.items() if pp in own and p not in own}
        own |= more
        grown = bool(more)
    return own


def sample(path, stop, world_pids):
    """Every 0.5 s: card clock, power, temperature, load, and busy cores split into this block's processes, the
    world-bf16 worker and everything else."""
    hw = (glob.glob(f"{SYS}/device/hwmon/hwmon*") or [""])[0]
    hz = os.sysconf("SC_CLK_TCK")
    me = os.getpid()
    busy0, procs0 = cpu_ticks()
    t0 = time.time()
    with open(path, "w") as f:
        f.write("t_s,aiclk_mhz,core_power_uw,temp_mc,load1,busy_cores,own_cores,world_cores,other_cores\n")
        while not stop.is_set():
            stop.wait(0.5)
            busy1, procs1 = cpu_ticks()
            t1 = time.time()
            dt = (t1 - t0) * hz

            def used(pids):
                return sum(procs1[p][1] - procs0[p][1] for p in pids if p in procs0 and p in procs1) / dt

            busy = (busy1 - busy0) / dt
            own = used(descendants(procs1, me))
            world_ = used(world_pids)
            f.write(f"{t1:.2f},{read(SYS + '/tt_aiclk')},{read(hw + '/power1_input')},{read(hw + '/temp1_input')},"
                    f"{os.getloadavg()[0]:.2f},{busy:.2f},{own:.2f},{world_:.2f},{max(0.0, busy - own - world_):.2f}\n")
            f.flush()
            busy0, procs0, t0 = busy1, procs1, t1


def other_cores(seconds=5.0):
    """Cores busy with anything but the world-bf16 worker (and this script), over `seconds`."""
    hz = os.sysconf("SC_CLK_TCK")
    world_pids = [int(p) for p in sh("pgrep", "-f", "[w]orld_check\\.py").split()]
    busy0, procs0 = cpu_ticks()
    time.sleep(seconds)
    busy1, procs1 = cpu_ticks()
    mine = descendants(procs1, os.getpid()) | set(world_pids)
    used = sum(procs1[p][1] - procs0[p][1] for p in mine if p in procs0 and p in procs1)
    return max(0.0, (busy1 - busy0 - used) / (seconds * hz))


def wait_quiet(limit):
    """Wait until other work uses under 1 core in RM_QUIET_CHECKS (default 4) checks of 5 s in a row; None when
    `limit` seconds pass first."""
    t0, ok = time.time(), 0
    need = int(os.environ.get("RM_QUIET_CHECKS", "4"))
    while time.time() - t0 < limit:
        x = other_cores()
        ok = ok + 1 if x < 1.0 else 0
        if ok >= need:
            return {"waited_s": round(time.time() - t0, 1), "other_cores_last": round(x, 2)}
        if not ok:
            time.sleep(25)
    return None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out, tag, kind, cap, timeout = sys.argv[1:6]
    assert sys.argv[6] == "--" and kind in ("card", "cpu")
    cmd = sys.argv[7:]
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{tag}.meta.json").exists():
        sys.exit(f"{tag}: already recorded, not overwritten")
    cwd = out.parent / "cwd"
    cwd.mkdir(exist_ok=True)
    locks = []
    if int(cap) > 12000:
        locks += ["flock", "-n", "-E", "75", f"{HOME}/.ram.lock"]
    if kind == "card":
        locks += ["flock", "-n", "-E", "75", f"{HOME}/.p150.lock"]
    full = locks + ["timeout", "-k", "30", timeout, "systemd-run", "--user", "--scope", "-q",
                    "-p", f"MemoryMax={cap}M", "-p", "MemorySwapMax=0", "nice", "-n", "10"] + cmd
    gate = None
    if os.environ.get("RM_WAIT_QUIET"):
        gate = wait_quiet(int(os.environ["RM_WAIT_QUIET"]))
        if gate is None:
            print(f"{tag}: NOT QUIET within {os.environ['RM_WAIT_QUIET']} s, nothing ran")
            sys.exit(76)
    before = snapshot()
    stop = threading.Event()
    tel = out / f"{tag}.tel.csv"
    th = threading.Thread(target=sample, args=(tel, stop, [p["pid"] for p in before["world_bf16"]["processes"]]))
    th.start()
    t0 = time.time()
    with open(out / f"{tag}.log", "wb") as log:
        rc = subprocess.run(full, stdout=log, stderr=subprocess.STDOUT, cwd=cwd).returncode
    secs = round(time.time() - t0, 1)
    stop.set()
    th.join()
    if rc == 75:
        for p in (tel, out / f"{tag}.log"):
            p.unlink()
        print(f"{tag}: BUSY (lock held by another job), nothing ran")
        sys.exit(75)
    after = snapshot()
    rows = [l.split(",") for l in tel.read_text().splitlines()[1:]]
    clk = [int(r[1]) for r in rows if r[1]]
    other = sorted(float(r[8]) for r in rows)
    meta = {"quiet_gate": gate, "tag": tag, "kind": kind, "memory_max_mb": int(cap), "timeout_s": int(timeout), "command": full,
            "rc": rc, "seconds": secs, "before": before, "after": after,
            "telemetry": {"samples": len(rows), "aiclk_max_mhz": max(clk) if clk else None,
                          "aiclk_fraction_at_1350": round(sum(c >= 1350 for c in clk) / len(clk), 3) if clk else None,
                          "other_cores_mean": round(sum(other) / len(other), 2) if other else None,
                          "other_cores_p90": other[int(0.9 * (len(other) - 1))] if other else None},
            "log_sha256": sha(out / f"{tag}.log"), "telemetry_sha256": sha(tel)}
    (out / f"{tag}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{tag}: rc={rc} {secs}s load {before['loadavg'][0]} -> {after['loadavg'][0]} "
          f"aiclk {before['aiclk_mhz']} -> {after['aiclk_mhz']} (max {meta['telemetry']['aiclk_max_mhz']}) "
          f"other cores mean {meta['telemetry']['other_cores_mean']}")
    sys.exit(rc)


if __name__ == "__main__":
    main()

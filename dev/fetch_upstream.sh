#!/bin/bash
# Fetch the two pinned MONAI Model Zoo bundles (configs, docs, scripts, models/model.pt; about 0.34 GB) from the
# Hugging Face Hub at the revisions of upstream.lock.json into refs/bundles/<name>/, then check every sha256.
# Usage: dev/fetch_upstream.sh [bundles_dir]   (default refs/bundles; an existing complete copy is only checked)
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${1:-refs/bundles}
python3 - "$dest" <<'PY'
import hashlib, json, os, subprocess, sys
dest = sys.argv[1]
lock = json.load(open("upstream.lock.json"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
bad = []
for name, b in lock["bundles"].items():
    for rel, e in b["files"].items():
        p = os.path.join(dest, name, rel)
        if not os.path.isfile(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            url = f"{b['repository']}/resolve/{b['revision']}/{rel}"
            subprocess.run(["curl", "-sSfL", "-m", "1800", "-o", p, url], check=True)
        if os.path.getsize(p) != e["bytes"] or sha(p) != e["sha256"]:
            bad.append(p)
    print(name, b["revision"][:12], "OK" if not any(x.startswith(os.path.join(dest, name)) for x in bad) else "MISMATCH")
sys.exit(1 if bad else 0)
PY
chmod a-w "$dest"/*/models/model.pt

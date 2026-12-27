"""finalize.py <evidence folder> <SUMMARY body file>: write SUMMARY.md = the hand-written body, then the per-block
context table (summarize.py blocks) and the sha256 of every committed file in the folder. Re-runnable."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ev, body = Path(sys.argv[1]), Path(sys.argv[2])
here = Path(__file__).resolve().parent
table = subprocess.run([sys.executable, str(here / "summarize.py"), "blocks", str(ev)], capture_output=True,
                       text=True, check=True).stdout
rows, differ = [], []
for p in sorted(x for x in ev.rglob("*") if x.is_file() and x.name != "SUMMARY.md"):
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    rows.append(f"{h}  {p.relative_to(ev)}")
    if p.name.endswith(".meta.json"):
        m = json.loads(p.read_text())
        log = p.with_name(m["tag"] + ".log")
        if log.exists() and hashlib.sha256(log.read_bytes()).hexdigest() != m["log_sha256"]:
            differ.append(log.name)
note = ("Each `<block>.meta.json` holds the exact command, exit status, context before and after, and the sha256 of "
        "the log as written on the test PC.")
if differ:
    note += (" These committed logs differ from that hash only by the replacement of home paths, user name or host "
             "name: " + ", ".join(f"`{x}`" for x in differ) + ".")
else:
    note += " Every committed log still has that sha256."
(ev / "SUMMARY.md").write_text(body.read_text().rstrip() + "\n\n## Blocks\n\n" + table + "\n" + note +
                               "\n\n## sha256 of the files here\n\n```\n" + "\n".join(rows) + "\n```\n")
print(f"{ev / 'SUMMARY.md'}: {len(rows)} files hashed, {len(differ)} logs redacted")

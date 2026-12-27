# Shared by the speed re-measure run scripts (2026-12-25): one recorded block through rm_run.py, three tries when a
# lock is busy (4 min apart), stop at the first failure. A block already recorded is skipped.
J=$HOME/jobs/remeasure-2026-12-25
T=$J/tools

block() { # tag kind cap timeout script
  local tag=$1 kind=$2 cap=$3 to=$4 script=$5 try rc
  [ -f "$OUT/$tag.meta.json" ] && { echo "$tag: recorded already, skipped"; return 0; }
  for try in 1 2 3; do
    python3 -I "$T/rm_run.py" "$OUT" "$tag" "$kind" "$cap" "$to" -- bash -c "$script"
    rc=$?
    [ $rc -ne 75 ] && break
    [ $try -lt 3 ] && sleep 240
  done
  [ $rc -eq 75 ] && echo "$tag: BLOCKED after 3 tries (lock busy)"
  [ $rc -eq 0 ] || { echo "$tag: rc=$rc"; exit $rc; }
}

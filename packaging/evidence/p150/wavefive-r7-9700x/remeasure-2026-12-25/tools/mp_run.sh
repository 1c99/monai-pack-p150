#!/bin/bash
# MONAI pack speed re-measure (2026-12-25): code/scripts/bench.py as ~/jobs/monai-pack/report_job.sh ran it (canonical
# CPU environment and torch defaults), for the Swin UNETR tile and the RetinaNet crop.   bash mp_run.sh check|bench|threads
set -u
. "$(dirname "$0")/lib.sh"
R=$J/monai-pack-p150
OUT=$J/out/monai-pack
ENVC="cd $R; source dev/env.sh; source \$HOME/jobs/monai-pack/cases.env; export MONAI_PACK_BUNDLES=\$HOME/data/monai-pack-p150"
CAN="$ENVC; source dev/canonical.sh"
case ${1:?} in
  check)
    for g in swin lung; do
      block check_$g card 11500 900 "$ENVC; exec python -P $T/mp_check.py $g $R $OUT/check_$g.json"
    done ;;
  bench)
    for what in swin_tile lung_crop; do
      block ${what}_canonical card 11500 1800 "$CAN; exec python -P code/scripts/bench.py --what $what --out $OUT/bench_${what}_canonical.json"
      block ${what}_plain card 11500 1800 "$ENVC; exec python -P code/scripts/bench.py --what $what --out $OUT/bench_${what}_plain.json"
    done ;;
  threads)
    for g in swin lung; do
      block threads_$g cpu 11500 1800 "$ENVC; exec python -P $T/cpu_threads.py monai $g $R/code/scripts $OUT/threads_$g.json"
    done ;;
esac
echo "$1: done $(date -Is)"

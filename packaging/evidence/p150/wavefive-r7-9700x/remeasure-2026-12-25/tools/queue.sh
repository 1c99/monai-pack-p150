#!/bin/bash
# queue.sh <pid to wait for>: the other ports' blocks in priority order, after the NV volume job ends. A failing
# port does not stop the next one. NV window thread probe and the optional rows last.
. "$(dirname "$0")/lib.sh"
export RM_WAIT_QUIET=7200 RM_QUIET_CHECKS=1
tail --pid="$1" -f /dev/null
for step in "mp_run.sh check" "mp_run.sh bench" "ubm_run.sh check" "ubm_run.sh bench" "mn_run.sh bench" \
            "mn_run.sh default" "ubm_run.sh default" "mp_run.sh threads"; do
  echo "== $step $(date +%T)"
  bash "$T"/$step
done
echo "== threads nv $(date +%T)"
OUT=$J/out/nv-segment-ct
R=$J/nv-segment-ct-p150
( block threads_nv cpu 11500 1200 "export NVSEG_MONAI_SITE=\$HOME/jobs/monai/site; source $R/dev/env.sh; exec python -P $T/cpu_threads.py nv \$HOME/data/nv-segment-ct-p150/hf-afb51518/model.safetensors $R/eval/cache/dev $OUT/threads_nv.json" )
echo "== QUEUE DONE $(date -Is)"

#!/bin/bash
# Limiter profiles (not reported numbers), after the measured blocks.
. "$(dirname "$0")/lib.sh"
export RM_WAIT_QUIET=1800 RM_QUIET_CHECKS=1
OUT=$J/out/nv-segment-ct
R=$J/nv-segment-ct-p150
( block stages card 11500 900 "export NVSEG_MONAI_SITE=\$HOME/jobs/monai/site; source $R/dev/env.sh; exec python -P $T/stages.py nv \$HOME/data/nv-segment-ct-p150/hf-afb51518/model.safetensors $R/eval/cache/dev $OUT/stages.json" )
OUT=$J/out/monai-pack
R=$J/monai-pack-p150
for g in swin lung; do
  ( block stages_$g card 11500 900 "cd $R; source dev/env.sh; source \$HOME/jobs/monai-pack/cases.env; export MONAI_PACK_BUNDLES=\$HOME/data/monai-pack-p150; exec python -P $T/stages.py monai $g $R/code/scripts $OUT/stages_$g.json" )
done
echo "stages done $(date -Is)"

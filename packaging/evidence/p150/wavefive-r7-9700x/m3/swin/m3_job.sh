#!/bin/bash
# m3_job.sh <gate> <expected HEAD>: the one M3 device run of a gate from the clean .m2 worktree, then its score.
set -u
g=$1 want=$2
cd ~/ports/monai-pack-p150.m2
source dev/env.sh; source ~/jobs/monai-pack/cases.env
export MONAI_PACK_BUNDLES=$HOME/data/monai-pack-p150
head=$(git rev-parse HEAD)
echo "start $(date -Is) gate $g head $head"
case "$head" in "$want"*) ;; *) echo "HEAD $head is not $want"; exit 3;; esac
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "dirty checkout"; exit 3; }
bash dev/locked.sh 11500 3600 card python -P code/scripts/run_gate.py device --gate "$g"
echo "device rc=$? $(date -Is)"
python -P code/scripts/run_gate.py score --gate "$g"
echo "score rc=$? $(date -Is)"

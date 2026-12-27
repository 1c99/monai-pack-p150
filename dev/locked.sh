#!/bin/bash
# Run one command on the shared test PC under the shared-machine rules:
#   dev/locked.sh <MemoryMax MB> <timeout s> card|cpu <cmd...>
# card: under flock ~/.p150.lock. A cap above 12000 MB also takes ~/.ram.lock first (always ram, then p150).
# The command runs in its own systemd scope with the memory cap, no swap, nice 10 and a timeout.
set -u
cap=$1 to=$2 kind=$3
shift 3
locks=()
[ "$cap" -gt 12000 ] && locks+=(flock "$HOME/.ram.lock")
[ "$kind" = card ] && locks+=(flock "$HOME/.p150.lock")
shown="${locks[*]:-no lock}"
echo "$(date '+%F %T') waiting for: ${shown//"$HOME"/"~"}" >&2
exec "${locks[@]}" timeout "$to" systemd-run --user --scope -q -p MemoryMax="$cap"M -p MemorySwapMax=0 nice -n 10 "$@"

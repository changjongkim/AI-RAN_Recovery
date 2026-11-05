#!/usr/bin/env bash
# N31 (Section 5.9, 2026-11-05): the real-time runs of Figure 14 (four GPUs, 4-24 cells, the rejection at the L1
# result, recovery deadline 11.0 ms) with the uplink slots of other TDD patterns (exp/n16_runtime.sh PATTERN,
# src/runtime/pattern).  DDDSU through the pattern mask checks the mask against the runs with 2.5 ms periods; DDSUU and
# DSUUU have two and three uplink slots per 2.5 ms, back to back.  Each run lasts 6 s (12000 slots of 0.5 ms).
#   usage (on a GPU allocation): bash exp/n31_pattern.sh [SEED]
set -uo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_recovery
seed=${1:-1}
common="RT_GPUS=4 PERIODS=12000 DEADLINE=11.0 N16_DATA=n16_uma_f35 BOUND=6.8"
reverb="CONTROLLER=$PWD/src/runtime/controller_arrival.py NRX_FLAGS=arrival_pred=6.0,arrival_margin=0.15"
rc=0
for step in "DDDSU all" "DDSUU all" "DDSUU off" "DSUUU all" "DSUUU off"; do
  read -r pattern pol <<<"$step"
  extra=""; [ "$pol" = all ] && extra=$reverb
  echo "##### $pattern $pol seed $seed $(date +%T)"
  env $common $extra PATTERN=$pattern bash exp/n16_runtime.sh $pol "4 8 12 16 20 24" $seed || rc=1
done
echo "##### done $(date +%T) rc=$rc"
exit $rc

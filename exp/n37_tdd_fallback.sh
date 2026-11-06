#!/usr/bin/env bash
# N37 (Section 5.7, 2026-11-05): DDSUU with four cells on four GPUs (one cell per GPU) for seeds 2 and 3, next to seed 1
# of N31/N34: L1 only, Reverb as in Figure 14 (same GPU priority as the L1), and Reverb with the recoveries at a lower
# MPS priority than the L1 (exp/n16_runtime.sh PATTERN, NRX_PRIORITY, src/runtime/pattern).  With more cells per GPU,
# the L1 of DDSUU has no room for a recovery (N34), and Reverb runs no recovery: those runs are the L1-only runs of N31.
#   usage (on a GPU allocation): bash exp/n37_tdd_fallback.sh
set -uo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_recovery
common="RT_GPUS=4 PERIODS=12000 DEADLINE=11.0 N16_DATA=n16_uma_f35 BOUND=6.8 PATTERN=DDSUU"
reverb="CONTROLLER=$PWD/src/runtime/controller_arrival.py NRX_FLAGS=arrival_pred=6.0,arrival_margin=0.15"
rc=0
for seed in ${SEEDS:-2 3}; do
  echo "##### seed $seed low priority $(date +%T)"; env $common $reverb NRX_PRIORITY=low bash exp/n16_runtime.sh all "4" $seed | grep "^{" || rc=1
  echo "##### seed $seed same priority $(date +%T)"; env $common $reverb bash exp/n16_runtime.sh all "4" $seed | grep "^{" || rc=1
  echo "##### seed $seed L1 only $(date +%T)"; env $common bash exp/n16_runtime.sh off "4" $seed | grep "^{" || rc=1
done
echo "##### done $(date +%T) rc=$rc"
exit $rc

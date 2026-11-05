#!/usr/bin/env bash
# N34 (2026-11-05): DDSUU real-time runs of N31 with the recovery lanes on part of each GPU (exp/n16_runtime.sh
# NRX_SLICE): the L1 keeps NRX_SLICE of the 108 SMs of an A100 to itself.  N31 made 34% of the L1 results late from 4
# cells with the recoveries on the whole GPU.   usage (on a GPU allocation): bash exp/n34_slice.sh [SEED]
set -uo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_recovery
seed=${1:-1}
rc=0
for slice in ${SLICES:-28 54}; do
  [ "$slice" = 0 ] && slice=""
  echo "##### DDSUU all slice ${slice:-none} priority ${NRX_PRIORITY:-normal} seed $seed $(date +%T)"
  env RT_GPUS=4 PERIODS=12000 DEADLINE=11.0 N16_DATA=n16_uma_f35 BOUND=6.8 \
      CONTROLLER=$PWD/src/runtime/controller_arrival.py NRX_FLAGS=arrival_pred=6.0,arrival_margin=0.15 \
      PATTERN=DDSUU NRX_SLICE=$slice NRX_PRIORITY=${NRX_PRIORITY:-} bash exp/n16_runtime.sh all "${CELLS:-4 8 12}" $seed || rc=1
done
echo "##### done $(date +%T) rc=$rc"
exit $rc

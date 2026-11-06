#!/usr/bin/env bash
# N40 runs for another seed (SEED, default 2): targets 1% and 3%, the L1 alone and Reverb (the rejection at the L1 result, as Figure 14), four GPUs with 4
set -uo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_recovery
for target in 0.01 0.03; do
  echo "##### target $target off $(date +%T)"; TARGET=$target bash exp/n40_runtime_la.sh off "4 16" ${SEED:-2}
  echo "##### target $target all $(date +%T)"; TARGET=$target CONTROLLER=$PWD/src/runtime/controller_arrival.py \
      NRX_FLAGS=arrival_pred=6.0,arrival_margin=0.15 bash exp/n40_runtime_la.sh all "4 16" ${SEED:-2}
done
echo "##### done $(date +%T)"

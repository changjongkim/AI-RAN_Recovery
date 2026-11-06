#!/usr/bin/env bash
# N36 seeds 2-3 for four users on four GPUs: five iterations (the most recovered with seed 1, bound 8.8 ms and arrival
# prediction 7.6 ms of its seed-1 path) and the L1 alone, 4/8/12 cells, with the tags of seed 1.
#   usage (on a GPU allocation): bash exp/n36_seeds.sh
set -uo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_recovery
common="RT_GPUS=4 DEADLINE=11.0 N16_DATA=n16_uma_f35 USERS=4"
for seed in ${SEEDS:-2 3}; do
  echo "##### seed $seed five iterations $(date +%T)"
  env $common NRX_ITERS=5 BOUND=8.8 CONTROLLER=$PWD/src/runtime/controller_arrival.py NRX_FLAGS=arrival_pred=7.6,arrival_margin=0.15 \
      bash exp/n16_runtime.sh all "4 8 12" $seed | grep -c "^{"
  echo "##### seed $seed L1 only $(date +%T)"
  env $common BOUND=6.8 bash exp/n16_runtime.sh off "4 8 12" $seed | grep -c "^{"
done
echo "##### done $(date +%T)"

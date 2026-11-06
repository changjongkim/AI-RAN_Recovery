#!/usr/bin/env bash
# N38 seeds 2-3: the iteration counts that recover the most at 8-24 cells with seed 1 (six and five), with the bound and
# arrival prediction of their seed-1 path runs (fixed, so every seed shares the tag of seed 1).
#   usage (on a GPU allocation): bash exp/n38_seeds.sh
set -uo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_recovery
for spec in "6 5.7 4.7" "5 5.2 4.2"; do
  read -r it bound pred <<<"$spec"
  for seed in ${SEEDS:-2 3}; do
    echo "##### it$it seed $seed $(date +%T)"
    env RT_GPUS=4 DEADLINE=11.0 N16_DATA=n16_uma_f35 NRX_ITERS=$it BOUND=$bound CONTROLLER=$PWD/src/runtime/controller_arrival.py \
        NRX_FLAGS=arrival_pred=$pred,arrival_margin=0.15 bash exp/n16_runtime.sh all "4 8 12 16 20 24" $seed | grep -c "^{"
  done
done
echo "##### done $(date +%T)"

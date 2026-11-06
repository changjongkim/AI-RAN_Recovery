#!/usr/bin/env bash
# N35 (Section 5.3 and Discussion, 2026-11-05): real-time runs with 3 and 4 users per cell (exp/n16_runtime.sh USERS,
# src/runtime/users), on the slots of exp/n35_users_data.sh with the NRx fine-tuned for four users (src/engines/n32).
#   PHASE=path (default): one cell on one GPU, L1 only (seed 1) and every failed TB (the condition of the recovery path of Table 2, src/analysis/
#          recovery_path.py: tags rec16allb68d110_f35u<N>s<seed>_c1), seeds 1-3
#   PHASE=load: four GPUs, 4/8/12 cells, L1 only and Reverb (the rejection at the L1 result, as Figure 14), seed 1
# Before the runs, the channel estimate factor of each user count is fitted to the NVlabs estimate and checked
# (src/runtime/users/ls_factor.py).   usage (on a GPU allocation): [PHASE=load ARRIVAL_PRED_U3=8.3 ARRIVAL_PRED_U4=10.8 BOUND_U3=9.6 BOUND_U4=12.1 POLS=all] bash exp/n35_users_runtime.sh
set -uo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_recovery
source env.sh
for n in 3 4; do
  f=data/n35_uma_u$n/nv_mu${n}_lsfactor.npy
  [ -s $f ] || python3 src/runtime/users/ls_factor.py $(ls data/n35_gen_u$n/g*.npz | head -1) $f || exit 1
done
common="DEADLINE=11.0 N16_DATA=n16_uma_f35 BOUND=6.8"
rc=0
if [ "${PHASE:-path}" = path ]; then
  for n in ${USERS_LIST:-3 4}; do
    echo "##### L1 only u$n $(date +%T)"
    env $common USERS=$n bash exp/n16_runtime.sh off "1" 1 || rc=1
    for seed in 1 2 3; do
      echo "##### path u$n seed $seed $(date +%T)"
      env $common USERS=$n bash exp/n16_runtime.sh all "1" $seed || rc=1
    done
  done
else
  # load: the controller of each user count assumes its own path, as BOUND=6.8 and arrival_pred=6.0 for two users:
  # BOUND_U3/U4 the 99th percentile of the path runs plus 0.9 ms (src/analysis/recovery_path.bound_ms), rounded up to
  # 0.1 ms, and ARRIVAL_PRED_U3/U4 their median (first runs of 2026-11-05 18:10 had BOUND 6.8 and the 99th percentile)
  for n in ${USERS_LIST:-3 4}; do
    pred_var=ARRIVAL_PRED_U$n; pred=${!pred_var:?set $pred_var}
    bound_var=BOUND_U$n; bound=${!bound_var:-6.8}
    for pol in ${POLS:-off all}; do
      extra=""; [ "$pol" = all ] && extra="BOUND=$bound CONTROLLER=$PWD/src/runtime/controller_arrival.py NRX_FLAGS=arrival_pred=$pred,arrival_margin=0.15"
      echo "##### load u$n $pol $(date +%T)"
      env $common $extra RT_GPUS=4 USERS=$n bash exp/n16_runtime.sh $pol "4 8 12" 1 || rc=1
    done
  done
fi
echo "##### done $(date +%T) rc=$rc"
exit $rc

#!/usr/bin/env bash
# N36: rescue share and recovery path alone of the large NRx for 3-4 users with 8 (N32) and 4-7 (N36) iterations, on the
# slots of N35 (src/runtime/users/bench_rescue.py, one user count per GPU).  Results: results/n36/rescue_u<N>.json.
#   usage (on a GPU allocation, after exp/n36_iter_engines.sh): bash exp/n36_iter_rescue.sh
set -uo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
REC=/pscratch/sd/s/sgkim/kcj/airan_recovery
mkdir -p $REC/results/n36
pids=(); g=0
for n in ${USERS_LIST:-3 4}; do
  engines="$REC/src/engines/n32/nrx_large_mu4_273prb_${n}ue.trt"
  for it in ${ITERS:-7 6 5 4}; do f=$REC/src/engines/n36/nrx_large_mu4_273prb_${n}ue_it$it.trt; [ -s $f ] && engines="$engines $f"; done
  shifter --module=gpu --image="$AERIAL_IMAGE" --volume="$AERIAL_REPO:/opt/nvidia/cuBB" --volume="$SLOT_SCRIPTS:/backstop_slot" \
    --volume="$SOFTWALL_SCRIPTS:/softwall" --volume="$SOFTWALL_TASK1:/softwall_task1" --volume="$SOFTWALL_RUNTIME:/softwall_runtime" \
    --env=LD_LIBRARY_PATH="$GPU_LD_PATH" --env=PYTHONPATH=$REC/src/runtime/users:/backstop_slot:/opt/nvidia/cuBB/pyaerial/src:/softwall:/softwall_task1 \
    --env=CUDA_MODULE_LOADING=LAZY --env=CUDA_VISIBLE_DEVICES=$g --env=REC_LS_FACTOR=$REC/data/n35_uma_u$n/nv_mu${n}_lsfactor.npy \
    python3 $REC/src/runtime/users/bench_rescue.py --dataset $REC/data/n35_uma_u$n --profile nv_mu$n --engines $engines \
      --output $REC/results/n36/rescue_u$n.json > $REC/results/n36/rescue_u$n.log 2>&1 & pids+=($!)
  g=$((g + 1))
done
for p in "${pids[@]}"; do wait $p; done
for n in ${USERS_LIST:-3 4}; do grep -E "conventional fails|rescued" $REC/results/n36/rescue_u$n.log; done

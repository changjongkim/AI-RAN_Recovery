#!/usr/bin/env bash
# N35: bench_l1.py for 2, 3 and 4 users on GPU 0 (slot container).   usage (on a GPU allocation): bash src/runtime/users/bench_l1.sh
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
REC=/pscratch/sd/s/sgkim/kcj/airan_recovery
for spec in "$REC/data/n16_uma_f35 nv_mu2" "$REC/data/n35_uma_u3 nv_mu3" "$REC/data/n35_uma_u4 nv_mu4"; do
  read -r d p <<<"$spec"
  shifter --module=gpu --image="$AERIAL_IMAGE" --volume="$AERIAL_REPO:/opt/nvidia/cuBB" --volume="$SLOT_SCRIPTS:/backstop_slot" \
    --volume="$SOFTWALL_SCRIPTS:/softwall" --volume="$SOFTWALL_TASK1:/softwall_task1" \
    --env=LD_LIBRARY_PATH="$GPU_LD_PATH" --env=PYTHONPATH=$REC/src/runtime/users:/backstop_slot:/opt/nvidia/cuBB/pyaerial/src:/softwall:/softwall_task1 \
    --env=CUDA_MODULE_LOADING=LAZY --env=CUDA_VISIBLE_DEVICES=0 \
    python3 $REC/src/runtime/users/bench_l1.py --dataset $d --profile $p --calls 2000 ${RING:+--ring} 2>&1 | grep -E "per call|Error|error" | tail -3
done

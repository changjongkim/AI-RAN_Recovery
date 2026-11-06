#!/usr/bin/env bash
# N35: bench_l1.py for 3 users on the runtime's GPU ring, per-call times saved (results/n35_bench_l1_u3.npz).
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
REC=/pscratch/sd/s/sgkim/kcj/airan_recovery
shifter --module=gpu --image="$AERIAL_IMAGE" --volume="$AERIAL_REPO:/opt/nvidia/cuBB" --volume="$SLOT_SCRIPTS:/backstop_slot" \
  --volume="$SOFTWALL_SCRIPTS:/softwall" --volume="$SOFTWALL_TASK1:/softwall_task1" \
  --env=LD_LIBRARY_PATH="$GPU_LD_PATH" --env=PYTHONPATH=$REC/src/runtime/users:/backstop_slot:/opt/nvidia/cuBB/pyaerial/src:/softwall:/softwall_task1 \
  --env=CUDA_MODULE_LOADING=LAZY --env=CUDA_VISIBLE_DEVICES=0 \
  python3 $REC/src/runtime/users/bench_l1.py --dataset $REC/data/n35_uma_u3 --profile nv_mu3 --calls 2000 --ring --save $REC/results/n35_bench_l1_u3.npz 2>&1 | grep "per call"

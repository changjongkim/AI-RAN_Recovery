#!/usr/bin/env bash
# N41b: the host steps of the L1 setup split (Python config conversion, cuPHY setup phase 1), for three users on the
# ports of the profile (0, 2, 1) and on other port sets, and for two and four users (results/n41/bench_c.log).
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
REC=/pscratch/sd/s/sgkim/kcj/airan_recovery
run() {   # DATASET PROFILE PORTS
  shifter --module=gpu --image="$AERIAL_IMAGE" --volume="$AERIAL_REPO:/opt/nvidia/cuBB" --volume="$SLOT_SCRIPTS:/backstop_slot" \
    --volume="$SOFTWALL_SCRIPTS:/softwall" --volume="$SOFTWALL_TASK1:/softwall_task1" \
    --env=LD_LIBRARY_PATH="$GPU_LD_PATH" --env=PYTHONPATH=$REC/src/runtime/users:/backstop_slot:/opt/nvidia/cuBB/pyaerial/src:/softwall:/softwall_task1 \
    --env=CUDA_MODULE_LOADING=LAZY --env=CUDA_VISIBLE_DEVICES=${GPU:-0} \
    python3 $REC/src/runtime/users/bench_l1b.py --dataset $1 --profile $2 --input ring --gc on --calls 2000 ${3:+--ports $3} 2>&1 \
      | grep -v "CUPHY\|pusch_rx.cpp\|cuphy.hpp"
}
run $REC/data/n35_uma_u3 nv_mu3 ""
run $REC/data/n35_uma_u3 nv_mu3 0,1,2
run $REC/data/n35_uma_u3 nv_mu3 0,2,3
run $REC/data/n35_uma_u4 nv_mu4 ""

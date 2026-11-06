#!/usr/bin/env bash
# N41: bench_l1b.py for 2, 3 and 4 users with the input on the runtime's ring, in separate Fortran-order and C-order
# arrays, and with Python's garbage collector off (results/n41/).   usage (on a GPU allocation): bash src/runtime/users/bench_l1b.sh
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
REC=/pscratch/sd/s/sgkim/kcj/airan_recovery; mkdir -p $REC/results/n41
run() {   # DATASET PROFILE INPUT GC
  shifter --module=gpu --image="$AERIAL_IMAGE" --volume="$AERIAL_REPO:/opt/nvidia/cuBB" --volume="$SLOT_SCRIPTS:/backstop_slot" \
    --volume="$SOFTWALL_SCRIPTS:/softwall" --volume="$SOFTWALL_TASK1:/softwall_task1" \
    --env=LD_LIBRARY_PATH="$GPU_LD_PATH" --env=PYTHONPATH=$REC/src/runtime/users:/backstop_slot:/opt/nvidia/cuBB/pyaerial/src:/softwall:/softwall_task1 \
    --env=CUDA_MODULE_LOADING=LAZY --env=CUDA_VISIBLE_DEVICES=${GPU:-0} \
    python3 $REC/src/runtime/users/bench_l1b.py --dataset $1 --profile $2 --input $3 --gc $4 --calls 2000 \
      --output $REC/results/n41/${2}_$3_gc$4.npz 2>&1 | grep -v "CUPHY\|pusch_rx.cpp\|cuphy.hpp"
}
for spec in "n35_uma_u3 nv_mu3 ring on" "n35_uma_u3 nv_mu3 fortran on" "n35_uma_u3 nv_mu3 c on" "n35_uma_u3 nv_mu3 ring off" \
            "n16_uma_f35 nv_mu2 ring on" "n35_uma_u4 nv_mu4 ring on"; do
  read -r d p i g <<<"$spec"
  run $REC/data/$d $p $i $g
done

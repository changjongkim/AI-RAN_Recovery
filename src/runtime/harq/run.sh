#!/usr/bin/env bash
# One closed-loop run under MPS on the four GPUs (harq_rt.py).   bash run.sh CONFIG.json OUTPUT.json
set -euo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_cloudlab
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
require_allocation
HERE=$(cd "$(dirname "$0")" && pwd)
export SOFTWALL_MPS_GPU=0,1,2,3
softwall_mps_start
trap softwall_mps_stop EXIT
shifter --module=gpu --image="$AERIAL_IMAGE" \
    --volume="$AERIAL_REPO:/opt/nvidia/cuBB" --volume="$SOFTWALL_SCRIPTS:/softwall" \
    --volume="$SOFTWALL_TASK1:/softwall_task1" --volume="$SOFTWALL_RUNTIME:/softwall_runtime" \
    --volume="$SLOT_SCRIPTS:/backstop_slot" \
    --env=LD_LIBRARY_PATH="$GPU_LD_PATH" \
    --env=PYTHONPATH=$HERE/../users:/backstop_slot:/opt/nvidia/cuBB/pyaerial/src:/softwall:/softwall_task1 \
    --env=CUDA_MODULE_LOADING=LAZY --env=CUDA_VISIBLE_DEVICES=0,1,2,3 \
    ${REC_LS_FACTOR:+--env=REC_USERS_MCS=$REC_USERS_MCS --env=REC_LS_FACTOR=$REC_LS_FACTOR} \
    python3 $HERE/${HARQ_RT:-harq_rt.py} launch --config "$1" --output "$2"

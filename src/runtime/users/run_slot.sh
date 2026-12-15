#!/usr/bin/env bash
# run_slot.sh of the slot runtime (airan_cloudlab/scripts_for_node/backstop_slot, read only) with this directory first
# on PYTHONPATH (sitecustomize.py: the profiles nv_mu3 and nv_mu4, and the channel estimate factor of REC_LS_FACTOR);
# otherwise the same.   REC_LS_FACTOR=... bash run_slot.sh <config.json> <output.json>
set -euo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
require_allocation
config=$1
output=$2
HERE=$(cd "$(dirname "$0")" && pwd)
export SOFTWALL_MPS_GPU=0,1,2,3
softwall_mps_start
trap softwall_mps_stop EXIT
shifter --module=gpu --image="$AERIAL_IMAGE" \
    --volume="$AERIAL_REPO:/opt/nvidia/cuBB" \
    --volume="$SOFTWALL_SCRIPTS:/softwall" \
    --volume="$SOFTWALL_TASK1:/softwall_task1" \
    --volume="$SOFTWALL_RUNTIME:/softwall_runtime" \
    --volume="$SLOT_SCRIPTS:/backstop_slot" \
    --env=LD_LIBRARY_PATH="$GPU_LD_PATH" \
    --env=PYTHONPATH=$HERE:/backstop_slot:/opt/nvidia/cuBB/pyaerial/src:/softwall:/softwall_task1 \
    --env=CUDA_MODULE_LOADING=LAZY --env=CUDA_VISIBLE_DEVICES=0,1,2,3 \
    ${REC_LS_FACTOR:+--env=REC_LS_FACTOR=$REC_LS_FACTOR} \
    ${REC_QPSK_ENGINE:+--env=REC_QPSK_ENGINE=$REC_QPSK_ENGINE} ${REC_USERS_MCS:+--env=REC_USERS_MCS=$REC_USERS_MCS} \
    python3 /backstop_slot/launch_slot.py --config "$config" --output "$output"

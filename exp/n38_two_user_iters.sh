#!/usr/bin/env bash
# N38 (Section 5.7, 2026-11-05): the published large NRx for two users with fewer iterations, sized by the load of the
# server.  Steps: (1) engines with 4-7 iterations (src/export_nrx.py --iterations, nrx_large.cfg, published weights) in
# src/engines/n38 and their GPU time (trtexec, as N32), with the engine of Figure 14 (eight iterations) as the
# reference; (2) the failed TBs of the conventional L1 each engine decodes on the slots of Figure 14 (data/n16_uma_f35,
# src/runtime/users/bench_rescue.py); (3) real-time runs as Figure 14 (four GPUs, 4-24 cells, seed 1, the rejection at
# the L1 result), the controller assuming the path of each iteration count (99th percentile of one cell on one GPU +
# 0.9 ms, arrival_pred = median), as exp/n36_iter_runtime.sh.
#   usage (on a GPU allocation): [STEPS="1 2 3"] [ITERS="7 6 5 4"] [SEEDS=1] bash exp/n38_two_user_iters.sh
set -uo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_recovery/env.sh
cd $REC
D=$REC/src/engines/n38; mkdir -p $D $RESULTS/n38
shapes_of() {
  python3 -c "
import json; m = json.load(open('$1'))['input_shapes']
print(','.join(k + ':' + 'x'.join(map(str, m[k])) for k in ('rx_slot_real', 'rx_slot_imag', 'h_hat_real', 'h_hat_imag')))"
}
ITERS=${ITERS:-7 6 5 4}
if [[ " ${STEPS:-1 2 3} " == *" 1 "* ]]; then
  pids=()
  for it in $ITERS; do
    stem=nrx_large_273prb_2ue_it$it
    [ -s $D/$stem.onnx ] && continue
    ( cd $NRX_REPO/scripts && tfgen python3 $REC/src/export_nrx.py --base-config nrx_large.cfg --num-tx 2 --iterations $it \
        --output-dir $D ) > $D/$stem.export.log 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  i=0; pids=()
  for it in $ITERS; do
    stem=nrx_large_273prb_2ue_it$it
    [ -s $D/$stem.trt ] && continue
    [ -s $D/$stem.onnx ] || { echo "no onnx $stem: $(tail -2 $D/$stem.export.log)"; continue; }
    ( GPU=$((i % 4)) rx trtexec --onnx=/rec/engines/n38/$stem.onnx --saveEngine=/rec/engines/n38/$stem.trt --skipInference --fp16 \
        --memPoolSize=workspace:4096 --shapes=$(shapes_of $D/$stem.json) > $D/$stem.build.log 2>&1 ) & pids+=($!)
    i=$((i + 1))
  done
  for p in "${pids[@]}"; do wait $p; done
  : > $RESULTS/n38/engines.txt
  ref=$RUNTIME/engines/nv/nrx_large_273prb_2ue
  for it in 8 $ITERS; do
    if [ $it = 8 ]; then f=/runtime/engines/nv/nrx_large_273prb_2ue.trt; j=$ref.json; else f=/rec/engines/n38/nrx_large_273prb_2ue_it$it.trt; j=$D/nrx_large_273prb_2ue_it$it.json; fi
    GPU=0 rx trtexec --loadEngine=$f --shapes=$(shapes_of $j) --warmUp=2000 --duration=10 > $RESULTS/n38/time_it$it.log 2>&1
    line=$(grep "GPU Compute Time: min" $RESULTS/n38/time_it$it.log | tail -1)
    echo "it$it mean_ms $(echo "$line" | sed -n 's/.*mean = \([0-9.]*\) ms.*/\1/p') p99_ms $(echo "$line" | sed -n 's/.*percentile(99%) = \([0-9.]*\) ms.*/\1/p')" | tee -a $RESULTS/n38/engines.txt
  done
fi
if [[ " ${STEPS:-1 2 3} " == *" 2 "* ]]; then
  source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
  engines="/softwall_runtime/engines/nv/nrx_large_273prb_2ue.trt"
  for it in $ITERS; do engines="$engines $D/nrx_large_273prb_2ue_it$it.trt"; done
  shifter --module=gpu --image="$AERIAL_IMAGE" --volume="$AERIAL_REPO:/opt/nvidia/cuBB" --volume="$SLOT_SCRIPTS:/backstop_slot" \
    --volume="$SOFTWALL_SCRIPTS:/softwall" --volume="$SOFTWALL_TASK1:/softwall_task1" --volume="$SOFTWALL_RUNTIME:/softwall_runtime" \
    --env=LD_LIBRARY_PATH="$GPU_LD_PATH" --env=PYTHONPATH=$REC/src/runtime/users:/backstop_slot:/opt/nvidia/cuBB/pyaerial/src:/softwall:/softwall_task1 \
    --env=CUDA_MODULE_LOADING=LAZY --env=CUDA_VISIBLE_DEVICES=0 \
    python3 $REC/src/runtime/users/bench_rescue.py --dataset $REC/data/n16_uma_f35 --profile nv_mu2 --engines $engines \
      --output $RESULTS/n38/rescue_u2.json > $RESULTS/n38/rescue_u2.log 2>&1
  grep -E "conventional fails|rescued" $RESULTS/n38/rescue_u2.log
fi
if [[ " ${STEPS:-1 2 3} " == *" 3 "* ]]; then
  common="RT_GPUS=4 DEADLINE=11.0 N16_DATA=n16_uma_f35"
  for it in $ITERS; do
    echo "##### path it$it $(date +%T)"
    env DEADLINE=11.0 N16_DATA=n16_uma_f35 BOUND=6.8 NRX_ITERS=$it bash exp/n16_runtime.sh all "1" 1 > /dev/null || continue
    read -r bound pred <<<"$(python3 - $it <<'PY'
import glob, json, math, sys
import numpy as np
it = sys.argv[1]
raw = "/pscratch/sd/s/sgkim/kcj/airan_cloudlab/results/backstop_slot/raw"
t = []
for d in glob.glob(f"{raw}/rec16allb68d110_f35i{it}s1_c1_rescue_none_j*_work"):
    for f in glob.glob(d + "/lane*.json"):
        r = np.array(json.load(open(f))["records"], dtype=float)
        if len(r): t.append((r[:, 3] - r[:, 2]) / 1e6)
t = np.concatenate(t)
print(f"{math.ceil((np.percentile(t, 99) + 0.9) * 10 - 1e-9) / 10:.1f} {math.ceil(np.median(t) * 10 - 1e-9) / 10:.1f}")
PY
)"
    for seed in ${SEEDS:-1}; do
      echo "##### load it$it bound $bound arrival_pred $pred seed $seed $(date +%T)"
      env $common NRX_ITERS=$it BOUND=$bound CONTROLLER=$PWD/src/runtime/controller_arrival.py \
          NRX_FLAGS=arrival_pred=$pred,arrival_margin=0.15 bash exp/n16_runtime.sh all "4 8 12 16 20 24" $seed | grep -E "^\{" | cut -c1-200
    done
  done
fi
echo "##### done $(date +%T)"

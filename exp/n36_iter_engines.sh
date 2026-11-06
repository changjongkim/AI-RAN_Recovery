#!/usr/bin/env bash
# N36 (Section 5.3, 2026-11-05): the large NRx fine-tuned for four users (nrx_large_mu4.cfg with
# results/u3n/nrx_large_mu4_final, the NRx of Figure 12 d and of N35) as TensorRT engines with fewer iterations of the
# network (src/export_nrx.py --iterations), for 3 and 4 users, and the GPU time of each engine (trtexec, 2 s warm-up then
# 10 s, as N32).  The engines with 8 iterations are those of N32.  Engines: src/engines/n36/.  Times: results/n36_engines.txt.
#   usage (on a GPU allocation): bash exp/n36_iter_engines.sh
set -uo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_recovery/env.sh
D=$REC/src/engines/n36; mkdir -p $D
OUT=$RESULTS/n36_engines.txt
W=$REC/results/u3n/nrx_large_mu4_final
shapes_of() {
  python3 -c "
import json; m = json.load(open('$1'))['input_shapes']
print(','.join(k + ':' + 'x'.join(map(str, m[k])) for k in ('rx_slot_real', 'rx_slot_imag', 'h_hat_real', 'h_hat_imag')))"
}
# exports on the CPU, in parallel
pids=()
for n in ${USERS_LIST:-3 4}; do
  for it in ${ITERS:-4 5 6 7}; do
    stem=nrx_large_mu4_273prb_${n}ue_it$it
    [ -s $D/$stem.onnx ] && continue
    ( cd $NRX_REPO/scripts && tfgen python3 $REC/src/export_nrx.py --base-config nrx_large_mu4.cfg --num-tx $n --weights $W \
        --iterations $it --output-dir $D ) > $D/$stem.export.log 2>&1 & pids+=($!)
  done
done
for p in "${pids[@]}"; do wait $p; done
# builds, one per GPU at a time
build() {   # STEM GPU
  [ -s $D/$1.trt ] && return 0
  [ -s $D/$1.onnx ] || { echo "no onnx for $1: $(tail -2 $D/$1.export.log)"; return 1; }
  GPU=$2 rx trtexec --onnx=/rec/engines/n36/$1.onnx --saveEngine=/rec/engines/n36/$1.trt --skipInference --fp16 \
      --memPoolSize=workspace:4096 --shapes=$(shapes_of $D/$1.json) > $D/$1.build.log 2>&1
  [ -s $D/$1.trt ] || { echo "build of $1 failed: $(tail -2 $D/$1.build.log)"; return 1; }
}
stems=(); for n in ${USERS_LIST:-3 4}; do for it in ${ITERS:-4 5 6 7}; do stems+=(nrx_large_mu4_273prb_${n}ue_it$it); done; done
i=0; pids=()
for s in "${stems[@]}"; do build $s $((i % 4)) & pids+=($!); i=$((i + 1)); [ $((i % 4)) = 0 ] && { for p in "${pids[@]}"; do wait $p; done; pids=(); }; done
for p in "${pids[@]}"; do wait $p; done
: > $OUT
for s in "${stems[@]}"; do
  [ -s $D/$s.trt ] || continue
  GPU=0 rx trtexec --loadEngine=/rec/engines/n36/$s.trt --shapes=$(shapes_of $D/$s.json) --warmUp=2000 --duration=10 > $D/$s.time.log 2>&1
  line=$(grep "GPU Compute Time: min" $D/$s.time.log | tail -1)
  echo "$s mean_ms $(echo "$line" | sed -n 's/.*mean = \([0-9.]*\) ms.*/\1/p') p99_ms $(echo "$line" | sed -n 's/.*percentile(99%) = \([0-9.]*\) ms.*/\1/p')" | tee -a $OUT
done

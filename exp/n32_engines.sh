#!/usr/bin/env bash
# N32 (Section 5.3 and Discussion, 2026-11-05): TensorRT engines of the large NRx fine-tuned for more users and
# antennas, and the GPU time of each engine on one slot of 273 PRBs (trtexec, 2 s warm-up then 10 s, as the published
# engines of 1-4 users in airan_cloudlab v38), with the engine of the real-time runs as the reference:
#   4 RX, 2-4 users: nrx_large_mu4.cfg with results/u3n/nrx_large_mu4_final (the NRx of Figure 12 d)
#   8 RX, 1-4 users: nrx_large_8rx_mu4.cfg with models/nrx_large_8rx_mu4c_u3s_weights (the NRx of Figure 12 e)
# Steps as exp/n21_export.sh (src/export_nrx.py, trtexec --fp16).  Engines: src/engines/n32/.
#   usage (on a GPU allocation): bash exp/n32_engines.sh
set -uo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_recovery/env.sh
D=$REC/src/engines/n32; mkdir -p $D
OUT=$RESULTS/n32_engines.txt
shapes_of() {
  python3 -c "
import json; m = json.load(open('$1'))['input_shapes']
print(','.join(k + ':' + 'x'.join(map(str, m[k])) for k in ('rx_slot_real', 'rx_slot_imag', 'h_hat_real', 'h_hat_imag')))"
}
time_engine() {   # NAME ENGINE(container path) SHAPES LOG
  GPU=0 rx trtexec --loadEngine=$2 --shapes=$3 --warmUp=2000 --duration=10 > $4 2>&1
  line=$(grep "GPU Compute Time: min" $4 | tail -1)
  mean=$(echo "$line" | sed -n 's/.*mean = \([0-9.]*\) ms.*/\1/p')
  median=$(echo "$line" | sed -n 's/.*median = \([0-9.]*\) ms.*/\1/p')
  p99=$(echo "$line" | sed -n 's/.*percentile(99%) = \([0-9.]*\) ms.*/\1/p')
  echo "$1 mean_ms $mean median_ms $median p99_ms $p99" | tee -a $OUT
}
: > $OUT
ref=/runtime/engines/nv/nrx_large_273prb_2ue
[ -s $RUNTIME/engines/nv/nrx_large_273prb_2ue.json ] && \
  time_engine reference_r4_u2 $ref.trt "$(shapes_of $RUNTIME/engines/nv/nrx_large_273prb_2ue.json)" $D/reference.time.log
rc=0
for spec in "nrx_large_mu4.cfg 4 $REC/results/u3n/nrx_large_mu4_final 2 3 4" \
            "nrx_large_8rx_mu4.cfg 8 $REC/models/nrx_large_8rx_mu4c_u3s_weights 1 2 3 4"; do
  read -r cfg ant weights users <<<"$spec"
  label=$(sed -n "s/^label *= *'\([^']*\)'.*/\1/p" $NRX_REPO/config/$cfg)
  for n in $users; do
    stem=${label}_273prb_${n}ue
    if [ ! -s $D/$stem.trt ]; then
      ( cd $NRX_REPO/scripts && tfgen python3 $REC/src/export_nrx.py --base-config $cfg --num-tx $n --weights $weights \
          --output-dir $D ) > $D/$stem.export.log 2>&1 || { echo "export of $stem failed"; tail -3 $D/$stem.export.log; rc=1; continue; }
      GPU=0 rx trtexec --onnx=/rec/engines/n32/$stem.onnx --saveEngine=/rec/engines/n32/$stem.trt --skipInference --fp16 \
          --memPoolSize=workspace:4096 --shapes=$(shapes_of $D/$stem.json) > $D/$stem.build.log 2>&1
      [ -s $D/$stem.trt ] || { echo "build of $stem failed"; tail -3 $D/$stem.build.log; rc=1; continue; }
    fi
    time_engine r${ant}_u$n /rec/engines/n32/$stem.trt "$(shapes_of $D/$stem.json)" $D/$stem.time.log
  done
done
exit $rc

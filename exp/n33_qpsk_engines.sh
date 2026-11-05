#!/usr/bin/env bash
# N33 (Section 5.9, 2026-11-05): TensorRT engines of the published NVlabs receivers trained for QPSK and 16QAM
# (nrx_large_var_mcs, nrx_rt_var_mcs) with the QPSK readout (src/export_nrx.py --head 0), two users, 273 PRBs, for the
# MCS 4-9 of the link adaptation ladder (exp/harq_mcs.sh QPSK_ENGINE, QPSK_SMALL_ENGINE).  Steps as exp/n21_export.sh.
#   usage (on a GPU allocation): bash exp/n33_qpsk_engines.sh      engines: src/engines/n33/
set -uo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_recovery/env.sh
D=$REC/src/engines/n33; mkdir -p $D
for label in nrx_large_var_mcs nrx_rt_var_mcs; do
  stem=${label}_273prb_2ue
  [ -s $D/$stem.trt ] && { echo "$stem exists"; continue; }
  ( cd $NRX_REPO/scripts && tfgen python3 $REC/src/export_nrx.py --base-config $label.cfg --num-tx 2 --head 0 \
      --output-dir $D ) > $D/$stem.export.log 2>&1 || { echo "export of $stem failed"; tail -3 $D/$stem.export.log; exit 1; }
  shapes=$(python3 -c "
import json; m = json.load(open('$D/$stem.json'))['input_shapes']
print(','.join(k + ':' + 'x'.join(map(str, m[k])) for k in ('rx_slot_real', 'rx_slot_imag', 'h_hat_real', 'h_hat_imag')))")
  GPU=0 rx trtexec --onnx=/rec/engines/n33/$stem.onnx --saveEngine=/rec/engines/n33/$stem.trt --skipInference --fp16 \
      --memPoolSize=workspace:4096 --shapes=$shapes > $D/$stem.build.log 2>&1
  [ -s $D/$stem.trt ] || { echo "build of $stem failed"; tail -3 $D/$stem.build.log; exit 1; }
  echo "$stem: engine $(du -h $D/$stem.trt | cut -f1), $(python3 -c "import json; m = json.load(open('$D/$stem.json')); print('MCS', m['mcs_index'], 'head', m['head'], 'bits', m['num_bits_per_symbol'], m['weights'])")"
done

#!/usr/bin/env bash
# N39 (Section 5.7, 2026-11-05): does the TensorRT engine of the real-time runs decode the same TBs as the NRx in the
# NVlabs TF code, and why does the NRx for four users decode 28% of the failures in Section 5.7 against 53% in Figure
# 12(d)?  Four-user slots (UMa 3.5 GHz, MCS 14, 4 RX) at the Eb/No points of N35 (6-12 dB) and of Figure 12(d)
# (10-18 dB), each decoded by the TF NRx with the weights of both (results/u3n/nrx_large_mu4_final); then the runtime's
# cuPHY L1 and the TensorRT engine on the same slots (bench_rescue.py), TB by TB.  Results: results/n39/.
#   usage (on a GPU allocation): bash exp/n39_tf_check.sh
set -uo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_recovery/env.sh
cd $REC; mkdir -p $RESULTS/n39
W=$REC/results/u3n/nrx_large_mu4_final
pids=()
for spec in "lo 0 6,8" "lo 1 10,12" "hi 2 10,12,14" "hi 3 16,18"; do
  read -r tag g ebno <<<"$spec"
  d=$DATA/n39_gen_$tag; mkdir -p $d; f=$d/g$g.npz
  [ -s $f ] && continue
  ( cd $NRX_REPO/scripts && tfgen python3 $REC/src/runtime/users/gen_users.py --base-config nrx_large_mu4.cfg --num-tx 4 \
      --channel UMa --carrier-ghz 3.5 --mcs 14 --ebno $ebno --slots 64 --batch 8 --gpu $g --nrx-weights $W --output $f ) \
      > $d/gen_g$g.log 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
grep -h "neural\|ebno" $DATA/n39_gen_*/gen_g*.log | grep -v "^{" | tail -12
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
for tag in lo hi; do
  out=$DATA/n39_uma_u4_$tag
  if [ ! -s $out/nv_mu4_meta.json ]; then
    GPU=0 rx python3 /rec/vendor/nv_build_dataset.py --input $(ls $DATA/n39_gen_$tag/g*.npz) --ebno all --profile nv_mu4 --output $out \
        > $DATA/n39_gen_$tag/build.log 2>&1 || { echo "build $tag failed"; tail -3 $DATA/n39_gen_$tag/build.log; continue; }
    python3 src/runtime/users/ls_factor.py $(ls $DATA/n39_gen_$tag/g*.npz | head -1) $out/nv_mu4_lsfactor.npy
  fi
  shifter --module=gpu --image="$AERIAL_IMAGE" --volume="$AERIAL_REPO:/opt/nvidia/cuBB" --volume="$SLOT_SCRIPTS:/backstop_slot" \
    --volume="$SOFTWALL_SCRIPTS:/softwall" --volume="$SOFTWALL_TASK1:/softwall_task1" --volume="$SOFTWALL_RUNTIME:/softwall_runtime" \
    --env=LD_LIBRARY_PATH="$GPU_LD_PATH" --env=PYTHONPATH=$REC/src/runtime/users:/backstop_slot:/opt/nvidia/cuBB/pyaerial/src:/softwall:/softwall_task1 \
    --env=CUDA_MODULE_LOADING=LAZY --env=CUDA_VISIBLE_DEVICES=0 --env=REC_LS_FACTOR=$out/nv_mu4_lsfactor.npy \
    python3 $REC/src/runtime/users/bench_rescue.py --dataset $out --profile nv_mu4 \
      --engines $REC/src/engines/n32/nrx_large_mu4_273prb_4ue.trt --output $RESULTS/n39/rescue_$tag.json > $RESULTS/n39/rescue_$tag.log 2>&1
  echo "== $tag"; grep -E "conventional fails|rescued|TF NRx" $RESULTS/n39/rescue_$tag.log
done

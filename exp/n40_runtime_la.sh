#!/usr/bin/env bash
# N40 (2026-11-05): closed-loop link adaptation at the low targets of Section 5.9 in the real-time runs.  As
# exp/n25_runtime_la.sh, with the ladder MCS 5-16 (QPSK at MCS 5-9) and a target of TARGET (0.01 or 0.03) of the TBs
# needing a retransmission (step down 0.25 per such TB, feedback 6 uplink periods = 15 ms, start MCS 8), on the slots of
# exp/n40_la_data.sh (SNR 14-24 dB).  The QPSK levels run the QPSK output of the published NRx trained for QPSK and 16QAM
# (src/engines/n33, REC_QPSK_ENGINE of src/runtime/users), the 16QAM levels the engine of Figure 14.  Raw results under
# rec40<policy>[flags]g<gpus>t<target %>n<SNR>s<seed>, src/analysis/n40_la_summary.py.
# usage: TARGET=0.01 bash exp/n40_runtime_la.sh POLICY "CELLS" SEED "SNRS"
#        env RT_GPUS (default 4), PERIODS (default 4800 = 12 s), RING (default 128), CONTROLLER, NRX_FLAGS
set -uo pipefail
pol=$1; cells=$2; seed=${3:-1}; snrs=${4:-14 16 18 20 22 24}; target=${TARGET:?0.01 or 0.03}; tpct=$(python3 -c "print(round(100 * $target))")
REC=/pscratch/sd/s/sgkim/kcj/airan_recovery
case $pol in off) nrx=off ;; all) nrx=rescue ;; *) echo "policy?"; exit 2 ;; esac
gpus=${RT_GPUS:-4}; periods=${PERIODS:-4800}; ring=${RING:-128}
x=""; [ -z "${NRX_FLAGS:-}" ] || x=$(echo "$NRX_FLAGS" | tr -cd 'a-z0-9')
cd /pscratch/sd/s/sgkim/kcj/airan_cloudlab || exit 1
rc=0
for snr in $snrs; do
  data=$REC/data/n40_la_s$snr
  [ -s $data/nv_mu2_m16_meta.json ] || { echo "no dataset $data (exp/n40_la_data.sh)"; rc=1; continue; }
  matrix=""; for c in $cells; do matrix="$matrix c$c:$nrx:none"; done
  out=$(SLOT_TAG=rec40${pol}${x}g${gpus}t${tpct}n${snr}s$seed SLOT_PERIODS=$periods SLOT_AI_RATE=4 \
    SLOT_EXTRA="--gpus $gpus --weak-fraction 1.0 --weak-profile nv_mu2_m16 --dataset $data --la 5,6,7,8,9,10,11,12,13,14,15,16:$target:0.25:6:3 --engine /softwall_runtime/engines/nv/nrx_large_273prb_2ue.trt --conv-ldpc-iterations 20 --nrx-ldpc-iterations 20 --lanes-per-gpu 1 --nrx-max-cb-fail 10 --rescue-deadline-ms 11.0 --nrx-bound-ms 6.8 --nrx-bound-corun-ms 6.8 --ring $ring --seed $((83000 + 1000 * seed)) --ring-offset $((8 * (seed - 1)))${NRX_FLAGS:+ --nrx-flags $NRX_FLAGS}${CONTROLLER:+ --controller $CONTROLLER}" \
    SLOT_MATRIX="$matrix" REC_QPSK_ENGINE=$REC/src/engines/n33/nrx_large_var_mcs_273prb_2ue.trt bash $REC/src/runtime/users/run_matrix.sh 2>&1)
  echo "$out" | grep -E "^===|FAILED"
  echo "$out" | grep -q "^FAILED" && rc=1
done
exit $rc

#!/usr/bin/env bash
# N16: one A100 runs the Layer 1 (cuPHY PUSCH, LDPC 20 iterations) of C cells every uplink slot (DDDSU, 2.5 ms, L1
# deadline 4.0 ms) and, for blocks that fail CRC, the large neural receiver on one recovery lane (recovery deadline
# 11.5 ms, a candidate is dropped when it cannot start by 11.5 - 7.6 ms); no AI.  The runtime is the slot runtime of
# airan_cloudlab (scripts_for_node/backstop_slot, read only) with our UMa slots (exp/n16_data.sh) and the large engine
# every HARQ run of this project decodes with (ENGINE_LARGE in env.sh, /softwall_runtime in the slot container); its
# raw results stay in airan_cloudlab/results/backstop_slot/raw under the tag rec16*, src/analysis/n16_summary.py
# collects them into results/n16/.
# usage: bash exp/n16_runtime.sh POLICY "CELLS" SEED     POLICY: off (L1 only) | all (every failed block) | val5 (slots
#        whose blocks have at most 5 failed code blocks in all, the runtime's value rule) | cb5 (as all: the runtime
#        applies the code-block limit only with the value rule; kept for the runs of 2026-10-29)
#        env: PERIODS (default 2400 = 6 s), BOUND (path time the controller assumes, default 7.6 ms as in the
#        Antiphase runs with AI; the path alone takes 5.3 ms; 6.8 is the reference since 2026-10-29): a candidate must
#        start by 11.5 - BOUND after release.  RT_GPUS (default 1): GPUs of the server, cell c on GPU c mod RT_GPUS, one
#        recovery lane per GPU, a failure goes to any free lane (S1, a four-GPU server)
set -uo pipefail
pol=$1; cells=$2; seed=${3:-1}
REC=/pscratch/sd/s/sgkim/kcj/airan_recovery
case $pol in off) nrx=off; cb=10 ;; all) nrx=rescue; cb=10 ;; cb5) nrx=rescue; cb=5 ;; val5) nrx=rescue_value; cb=5 ;;
  par) nrx=parallel; cb=10 ;; para) nrx=parallel_admit; cb=10 ;; naive) nrx=rescue_naive; cb=10 ;;
  *) echo "policy?"; exit 2 ;; esac
#        DEADLINE (recovery deadline in ms, default 11.5; 11.0 since 2026-10-29: the retransmission slot 15.0 ms minus the
#        grant lead of 4.0 ms) and N16_DATA (dataset, default n16_uma; n16_uma_f35 is the 3.5 GHz one) add to the tag.
#        NRX_FLAGS overrides the NeuralRx mechanisms of the runtime (make_config.py --nrx-flags) and adds its letters and
#        digits to the tag: admit=0 starts a recovery even after its latest start (no rejection), rank=value serves
#        TBs with fewer failed code blocks first (the TBs whose grant waits before those granted at once),
#        lanes=partner keeps the recovery of a cell on the GPU of that cell (no placement on another free GPU).
#        LANES (default 1): recoveries that may run at once on one GPU (2 or 4: concurrent runs, each slower; the
#        runtime starts the second one without a deadline check), adds l<LANES> to the tag.
#        More POLICY values (2026-10-29, the comparisons of Section 5): par (the large NRx for every TB at its
#        arrival, before the CRC, no rejection, on the GPU of the cell), para (every TB at its arrival, rejection after
#        the latest start, any free GPU), naive (after the CRC, no rejection, on the GPU of the cell).
#        CONTROLLER (2026-10-30): another controller script for the runtime, e.g. src/runtime/controller_arrival.py
#        (rejection at the L1 result, NRX_FLAGS arrival_pred=MS, exp/n30); the NRX_FLAGS letters keep the tag apart.
bound=${BOUND:-7.6}; gpus=${RT_GPUS:-1}; tagpol=$pol; [ "$bound" = 7.6 ] || tagpol=${pol}b${bound/./}
deadline=${DEADLINE:-11.5}; data=${N16_DATA:-n16_uma}
[ "$gpus" = 1 ] || tagpol=${tagpol}g$gpus
[ "${PERIODS:-2400}" = 2400 ] || tagpol=${tagpol}p${PERIODS}
[ "$deadline" = 11.5 ] || tagpol=${tagpol}d${deadline/./}
[ "$data" = n16_uma ] || tagpol=${tagpol}${data#n16_uma}
[ -z "${NRX_FLAGS:-}" ] || tagpol=${tagpol}$(echo "$NRX_FLAGS" | tr -cd 'a-z0-9')
lanes=${LANES:-1}; [ "$lanes" = 1 ] || tagpol=${tagpol}l$lanes
#        PATTERN (2026-11-05, Section 5.9): a TDD pattern such as DDSUU or DSUUU; the run uses 0.5 ms periods and
#        releases only the uplink slots of the pattern (src/runtime/pattern), adds t<PATTERN> to the tag.  PERIODS then
#        counts 0.5 ms slots (12000 = 6 s).
matrix_sh=scripts_for_node/backstop_slot/run_matrix.sh; pattern_opt=""
if [ -n "${PATTERN:-}" ]; then
  tagpol=${tagpol}t$PATTERN; matrix_sh=$REC/src/runtime/pattern/run_matrix.sh; pattern_opt=" --period-ms 0.5"
fi
#        NRX_SLICE (2026-11-05, N34): SMs of each GPU that the recoveries leave to the L1; the recovery lanes run in a
#        CUDA green context on the other SMs (make_config --ai-slice-sms N --nrx-off-slice 1, no AI), adds sl<N>.
#        NRX_PRIORITY=low (N34): the recovery lanes run at a lower MPS client priority than the L1 (pattern runs only,
#        src/runtime/pattern/sitecustomize.py), adds plo.
if [ "${NRX_PRIORITY:-}" = low ]; then
  [ -n "${PATTERN:-}" ] || { echo "NRX_PRIORITY needs PATTERN"; exit 2; }
  tagpol=${tagpol}plo; export REC_NRX_LOW_PRIORITY=1
fi
#        CONV_GROUP (N34): cells per conventional process, one cuPHY cell-group call per slot (make_config
#        --conv-runtime group --group-size N), adds cg<N>.
if [ -n "${CONV_GROUP:-}" ]; then
  tagpol=${tagpol}cg$CONV_GROUP; pattern_opt="$pattern_opt --conv-runtime group --group-size $CONV_GROUP"
fi
if [ -n "${NRX_SLICE:-}" ]; then
  tagpol=${tagpol}sl$NRX_SLICE; pattern_opt="$pattern_opt --ai-slice-sms $NRX_SLICE --nrx-off-slice 1"
fi
#        USERS (2026-11-05, N35): users per cell, 3 or 4: the profile nv_mu$USERS (src/runtime/users), the slots of
#        exp/n35_users_data.sh (data/n35_uma_u$USERS) and the NRx fine-tuned for four users as a TensorRT engine for
#        $USERS users (src/engines/n32), with the channel estimate the NRx was trained with (REC_LS_FACTOR); adds u$USERS.
prof=nv_mu2; dataset=$REC/data/$data; engine=/softwall_runtime/engines/nv/nrx_large_273prb_2ue.trt
if [ -n "${USERS:-}" ]; then
  [ -z "${PATTERN:-}" ] || { echo "USERS and PATTERN together are not supported"; exit 2; }
  tagpol=${tagpol}u$USERS; prof=nv_mu$USERS; dataset=$REC/data/n35_uma_u$USERS
  engine=$REC/src/engines/n32/nrx_large_mu4_273prb_${USERS}ue.trt; matrix_sh=$REC/src/runtime/users/run_matrix.sh
  #      NRX_ITERS (N36): the same NRx with that many iterations (src/engines/n36, src/export_nrx.py --iterations), adds i<N>
  if [ -n "${NRX_ITERS:-}" ]; then
    engine=$REC/src/engines/n36/nrx_large_mu4_273prb_${USERS}ue_it$NRX_ITERS.trt; tagpol=${tagpol}i$NRX_ITERS
    [ -s $engine ] || { echo "no engine $engine (exp/n36_iter_engines.sh)"; exit 1; }
  fi
  export SLOT_USERS=$USERS REC_LS_FACTOR=$dataset/${prof}_lsfactor.npy
  [ -s $REC_LS_FACTOR ] || { echo "no $REC_LS_FACTOR (src/runtime/users/ls_factor.py)"; exit 1; }
fi
#        NRX_ITERS without USERS (N38): the published large NRx for two users with that many iterations
#        (src/engines/n38, src/export_nrx.py --iterations), adds i<N>
if [ -z "${USERS:-}" ] && [ -n "${NRX_ITERS:-}" ]; then
  engine=$REC/src/engines/n38/nrx_large_273prb_2ue_it$NRX_ITERS.trt; tagpol=${tagpol}i$NRX_ITERS
  [ -s $engine ] || { echo "no engine $engine (exp/n38_two_user_iters.sh)"; exit 1; }
fi
[ -s $dataset/${prof}_meta.json ] || { echo "no dataset $dataset"; exit 1; }
matrix=""; for c in $cells; do matrix="$matrix c$c:$nrx:none"; done
cd /pscratch/sd/s/sgkim/kcj/airan_cloudlab || exit 1
out=$(SLOT_TAG=rec16${tagpol}s$seed SLOT_PERIODS=${PERIODS:-2400} SLOT_AI_RATE=4 \
  SLOT_EXTRA="--gpus $gpus --weak-fraction 1.0 --weak-profile $prof --dataset $dataset --engine $engine --conv-ldpc-iterations 20 --nrx-ldpc-iterations 20 --lanes-per-gpu $lanes --nrx-max-cb-fail $cb --rescue-deadline-ms $deadline --nrx-bound-ms $bound --nrx-bound-corun-ms $bound --ring 512 --seed $((83000 + 1000 * seed)) --ring-offset $((50 * (seed - 1)))${NRX_FLAGS:+ --nrx-flags $NRX_FLAGS}${CONTROLLER:+ --controller $CONTROLLER}$pattern_opt" \
  SLOT_PATTERN="${PATTERN:-}" SLOT_MATRIX="$matrix" bash $matrix_sh 2>&1)
echo "$out"
echo "$out" | grep -q "^FAILED" && exit 1
exit 0

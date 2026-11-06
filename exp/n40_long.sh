#!/usr/bin/env bash
# N40 long runs: target 1% converges slowly (the outer loop raises the MCS by 0.25 x 0.01 / 0.99 per received TB), so
# 60 s runs (24000 uplink periods) at four cells on four GPUs, the L1 alone and Reverb, SNR 14-24 dB, seed 11 (a seed
# of its own, so the 12 s runs of seeds 1-3 keep their tags).
set -uo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_recovery
echo "##### off $(date +%T)"; TARGET=0.01 PERIODS=24000 bash exp/n40_runtime_la.sh off "4" 11
echo "##### all $(date +%T)"; TARGET=0.01 PERIODS=24000 CONTROLLER=$PWD/src/runtime/controller_arrival.py \
    NRX_FLAGS=arrival_pred=6.0,arrival_margin=0.15 bash exp/n40_runtime_la.sh all "4" 11
echo "##### done $(date +%T)"

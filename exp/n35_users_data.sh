#!/usr/bin/env bash
# N35 slots (Section 5.3, real-time runs with 3-4 users): UMa at 3.5 GHz, 3 km/h, MCS 14, 273 PRBs, 4 RX, Eb/No
# 6/8/10/12 dB as the two-user slots of N16 (exp/n16_data.sh), 64 slots per point, 3 and 4 users on DMRS ports 0, 2, 1, 3
# (src/runtime/users/gen_users.py, which also keeps the NVlabs channel estimate at the pilots), built into runtime
# datasets of the profiles nv_mu3 and nv_mu4 (data/n35_uma_u3, data/n35_uma_u4).  Four GPUs: each user count on two.
#   usage (on a GPU allocation): bash exp/n35_users_data.sh
set -uo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_recovery/env.sh
pids=()
for spec in "3 0 6,8" "3 1 10,12" "4 2 6,8" "4 3 10,12"; do
  read -r n g ebno <<<"$spec"
  d=$DATA/n35_gen_u$n; mkdir -p $d; f=$d/g$g.npz
  [ -s $f ] && continue
  ( cd $NRX_REPO/scripts && tfgen python3 $REC/src/runtime/users/gen_users.py --base-config nrx_large_mu4.cfg --num-tx $n \
      --channel UMa --carrier-ghz 3.5 --mcs 14 --ebno $ebno --slots 64 --batch 8 --gpu $g --output $f ) \
      > $d/gen_g$g.log 2>&1 & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc = 0 ] || { echo "generation failed"; tail -3 $DATA/n35_gen_u*/gen_g*.log; exit 1; }
for n in 3 4; do
  out=$DATA/n35_uma_u$n
  [ -s $out/nv_mu${n}_meta.json ] && continue
  GPU=0 rx python3 /rec/vendor/nv_build_dataset.py --input $(ls $DATA/n35_gen_u$n/g*.npz) --ebno all --profile nv_mu$n \
      --output $out > $DATA/n35_gen_u$n/build.log 2>&1 || { echo "build u$n failed"; tail -5 $DATA/n35_gen_u$n/build.log; exit 1; }
  tail -1 $DATA/n35_gen_u$n/build.log
done

#!/usr/bin/env bash
# N36 (Section 5.3, 2026-11-05): real-time runs of the large NRx for 3-4 users with fewer iterations (exp/n16_runtime.sh
# USERS and NRX_ITERS).  For each user count and iteration count: one cell on one GPU (seed 1, bound 6.8 ms as the path
# runs of N35) gives the recovery path; the controller then assumes that path as for two users (bound = 99th percentile
# + 0.9 ms rounded up to 0.1 ms, arrival_pred = median, src/analysis/recovery_path.py), and four GPUs run 4/8/12 cells.
#   usage (on a GPU allocation): [SPECS="4:4 4:5 4:6 3:4 3:5 3:6 3:7"] bash exp/n36_iter_runtime.sh
set -uo pipefail
cd /pscratch/sd/s/sgkim/kcj/airan_recovery
source env.sh
common="DEADLINE=11.0 N16_DATA=n16_uma_f35"
rc=0
for spec in ${SPECS:-4:4 4:5 4:6 3:4 3:5 3:6 3:7}; do
  n=${spec%%:*}; it=${spec##*:}
  echo "##### path u$n it$it $(date +%T)"
  env $common BOUND=6.8 USERS=$n NRX_ITERS=$it bash exp/n16_runtime.sh all "1" 1 > /dev/null || { rc=1; continue; }
  read -r bound pred <<<"$(python3 - $n $it <<'PY'
import glob, json, math, sys
import numpy as np
n, it = sys.argv[1], sys.argv[2]
raw = "/pscratch/sd/s/sgkim/kcj/airan_cloudlab/results/backstop_slot/raw"
t = []
for d in glob.glob(f"{raw}/rec16allb68d110_f35u{n}i{it}s1_c1_rescue_none_j*_work"):
    for f in glob.glob(d + "/lane*.json"):
        r = np.array(json.load(open(f))["records"], dtype=float)
        if len(r): t.append((r[:, 3] - r[:, 2]) / 1e6)
t = np.concatenate(t)
print(f"{math.ceil((np.percentile(t, 99) + 0.9) * 10 - 1e-9) / 10:.1f} {math.ceil(np.median(t) * 10 - 1e-9) / 10:.1f}")
PY
)"
  echo "##### load u$n it$it bound $bound arrival_pred $pred $(date +%T)"
  env $common RT_GPUS=4 USERS=$n NRX_ITERS=$it BOUND=$bound CONTROLLER=$PWD/src/runtime/controller_arrival.py \
      NRX_FLAGS=arrival_pred=$pred,arrival_margin=0.15 bash exp/n16_runtime.sh all "4 8 12" 1 | grep -E "^===|^\{" | cut -c1-300 || rc=1
done
echo "##### done $(date +%T) rc=$rc"
exit $rc

#!/usr/bin/env bash
# run_matrix.sh of the slot runtime (airan_cloudlab, read only) for cells with 3-4 users (N35): after make_config.py
# (which sets num_ue 2 only for nv_mu2*), every cell of the profile nv_mu$SLOT_USERS gets num_ue $SLOT_USERS, and the
# run goes through run_slot.sh of this directory.
#   SLOT_USERS=4 REC_LS_FACTOR=... SLOT_MATRIX="c1:rescue:none" SLOT_TAG=... SLOT_EXTRA="... --weak-profile nv_mu4" bash run_matrix.sh
set -uo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
require_allocation
HERE=$(cd "$(dirname "$0")" && pwd)
tag=${SLOT_TAG:?}
users=${SLOT_USERS:-0}          # 0: no change of num_ue (N40, two-user link adaptation)
periods=${SLOT_PERIODS:-2400}
rate=${SLOT_AI_RATE:-4.0}
configs="$SOFTWALL_ROOT/run_state/backstop_slot/configs/$tag"
mkdir -p "$configs" "$SLOT_RESULTS/raw"
for entry in ${SLOT_MATRIX:?}; do
    IFS=: read -r cells nrx ai <<<"$entry"
    name="${tag}_${cells}_${nrx}_${ai}"
    config="$configs/$name.json"
    if [ -f "$SLOT_RESULTS/raw/${name}_j${SLURM_JOB_ID}.json" ]; then
        echo "=== $name (already done)"
        continue
    fi
    shifter --image="$AERIAL_IMAGE" bash -c "cd $SLOT_SCRIPTS && python3 make_config.py --cells ${cells#c} --nrx-policy $nrx --ai-policy $ai --periods $periods --ai-rate $rate ${SLOT_EXTRA:-} --output $config"
    [ "$users" = 0 ] || python3 - "$config" "$users" <<'PY' || { echo "FAILED $name (users)"; continue; }
import json, sys
path, users = sys.argv[1], int(sys.argv[2])
c = json.load(open(path))
weak = [cell for cell in c["cells"] if cell["profile"] == f"nv_mu{users}"]
assert weak, f"no cell of the profile nv_mu{users}"
for cell in weak:
    cell["num_ue"] = users
json.dump(c, open(path, "w"), indent=1)
PY
    echo "=== $name $(date +%T)"
    bash "$HERE/run_slot.sh" "$config" "$SLOT_RESULTS/raw/${name}_j${SLURM_JOB_ID}.json" \
        > "$SLOT_RESULTS/raw/${name}_j${SLURM_JOB_ID}.log" 2>&1 || echo "FAILED $name"
    grep -A 30 '^{' "$SLOT_RESULTS/raw/${name}_j${SLURM_JOB_ID}.log" | tr -d '\n ' | cut -c1-600; echo
done

#!/usr/bin/env bash
# run_matrix.sh of the slot runtime (airan_cloudlab, read only) for a TDD pattern: after make_config.py, the config
# gets activity {mode: pattern, pattern: $SLOT_PATTERN} and skip_periods scaled to the 0.5 ms period (the first 50 ms,
# as 20 periods of 2.5 ms), and the run goes through run_slot.sh of this directory.
#   SLOT_PATTERN=DDSUU SLOT_MATRIX="c8:rescue:none ..." SLOT_TAG=... SLOT_EXTRA="--period-ms 0.5 ..." bash run_matrix.sh
set -uo pipefail
source /pscratch/sd/s/sgkim/kcj/airan_cloudlab/scripts_for_node/backstop_slot/slot_env.sh
require_allocation
HERE=$(cd "$(dirname "$0")" && pwd)
tag=${SLOT_TAG:?}
pattern=${SLOT_PATTERN:?}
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
    python3 - "$config" "$pattern" <<'PY' || { echo "FAILED $name (pattern)"; continue; }
import json, sys
path, pattern = sys.argv[1], sys.argv[2]
c = json.load(open(path))
assert abs(float(c["period_ms"]) - 0.5) < 1e-9, "a TDD pattern needs --period-ms 0.5"
assert set(pattern) <= set("DSU") and "U" in pattern
c["activity"] = {"mode": "pattern", "pattern": pattern}
c["skip_periods"] = 100
json.dump(c, open(path, "w"), indent=1)
PY
    echo "=== $name $(date +%T)"
    bash "$HERE/run_slot.sh" "$config" "$SLOT_RESULTS/raw/${name}_j${SLURM_JOB_ID}.json" \
        > "$SLOT_RESULTS/raw/${name}_j${SLURM_JOB_ID}.log" 2>&1 || echo "FAILED $name"
    grep -A 30 '^{' "$SLOT_RESULTS/raw/${name}_j${SLURM_JOB_ID}.log" | tr -d '\n ' | cut -c1-600; echo
done

#!/usr/bin/env python3
"""E6: Receiver Selector on the closed-loop tables of cells with changing interference (data/e1/<set>).

The base station measures the noise plus interference of every slot with the L1 (cuPHY estimate from the DMRS, noise_db of
decode_hist.py) and knows the noise of its receiver.  A TB uses the NRx trained with interference if the measured interference
over noise of its first transmission is at least theta.  The slots after --evaluation of all sets calibrate the noise of the
receiver and one theta for every set and every iteration count (the most decoded TBs of the first transmission); the evaluation
uses the slots before.  Writes rec_sel<k>_* (the chosen receiver of every slot) into data/e1/<set>/table_m14.npz,
results/e1/value_<set>.json and results/e1/e6_select2.json.
usage: e6_select.py --sets mix34,mix14 --evaluation 3072"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REC = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("--sets", required=True)
p.add_argument("--evaluation", type=int, required=True)
a = p.parse_args()
sets = a.sets.split(",")
Z = {n: dict(np.load(REC / "data/e1" / n / "table_m14.npz")) for n in sets}
counts = sorted({k[7:8] for k in Z[sets[0]] if k.startswith("rec_pub")}, reverse=True)
S = {}
for n, z in Z.items():
    inr, noise, point = z["inr"], z["noise_db"][:, 0], z["point"]
    quiet = np.isnan(inr)
    rise = np.where(quiet, 0.0, 10 * np.log10(1 + 10 ** (np.nan_to_num(inr) / 10)))
    S[n] = {"level": noise + point + rise, "point": point, "rise": rise, "noise": noise, "quiet": quiet, "inr": inr,
            "cal": np.arange(len(point)) >= a.evaluation, "fail": ~z["conv_t0"]}
const = float(np.median(np.concatenate([s["level"][s["cal"] & s["quiet"]] for s in S.values()])))     # noise of the receiver at the power of the slot
for s in S.values():
    ratio = 10 ** ((s["noise"] - (const - s["point"] - s["rise"])) / 10) - 1
    s["meas"] = np.where(ratio > 1e-3, 10 * np.log10(np.maximum(ratio, 1e-3)), -30.0)
    s["true"] = np.where(s["quiet"], -np.inf, s["inr"])


def decoded(n, use, sel, k):
    """TBs decoded and failed TBs of the first transmission in the slots sel of set n."""
    m = S[n]["fail"] & sel[:, None]
    r = np.where(use[:, None], Z[n][f"rec_ici{k}_t0_h0"], Z[n][f"rec_pub{k}_t0_h0"])
    return int(r[m].sum()), int(m.sum())


grid = [x / 2 for x in range(-16, 21)]
sweep = {t: sum(decoded(n, S[n]["meas"] >= t, S[n]["cal"], k)[0] for n in sets for k in counts) for t in grid}
theta = max(sweep, key=lambda t: (sweep[t], -abs(t)))
out = {"noise_const": const, "theta_db": theta, "calibration_slots": sum(int(s["cal"].sum()) for s in S.values()),
       "calibration_failures": sum(int((s["fail"] & s["cal"][:, None]).sum()) for s in S.values()),
       "decoded_on_calibration_by_theta": {str(t): v for t, v in sweep.items()}, "sets": {}}
for n in sets:
    z, s = Z[n], S[n]
    use, ev = s["meas"] >= theta, ~s["cal"]
    for k in counts:
        for key in [x for x in z if x.startswith(f"rec_pub{k}_")]:
            z[key.replace(f"pub{k}", f"sel{k}")] = np.where(use[:, None], z[key.replace("pub", "ici")], z[key])
        z[f"use_ici{k}"] = use
    np.savez(REC / "data/e1" / n / "table_m14.npz", **z)
    pct = lambda use_, k: round(100 * np.divide(*decoded(n, use_, ev, k)), 2)
    one, none = np.ones(len(use), bool), np.zeros(len(use), bool)
    out["sets"][n] = {"trained_with_interference_pct_of_slots": 100 * float(use[ev].mean()),
                      "picked_by_slot_kind_pct": {"no interference": 100 * float(use[ev & s["quiet"]].mean()),
                                                  "interference": 100 * float(use[ev & ~s["quiet"]].mean())},
                      "decoded_pct_of_failures": {k: {"published": pct(none, k), "trained": pct(one, k), "selector": pct(use, k),
                                                      "selector_true_interference": pct(s["true"] >= theta, k)} for k in counts}}
print(json.dumps({k: v for k, v in out.items() if k != "decoded_on_calibration_by_theta"}, indent=1))
(REC / "results/e1/e6_select2.json").write_text(json.dumps(out, indent=1))
for n in sets:
    subprocess.run([sys.executable, str(REC / "src/analysis/e1_value.py"), "--set", n, "--evaluation", str(a.evaluation), "--engine", f"sel{counts[0]}"], check=True)

#!/usr/bin/env python3
"""E5 (docs/plan_unify_2026-12.md): Receiver Selector with the interference that the L1 measures.

selector.py chooses the receiver of every slot from the interference power that the generator used.  A base station has
only the noise-plus-interference estimate of its L1.  exp/harq_hist.sh NOISE_ONLY=1 generated the slots of the same runs
again (same seeds) and stored this estimate (cuPHY, from the DMRS) for every slot and transmission.  The thermal noise
of the receiver is known to the base station: here it is the estimate expected without interference at the noise power
of the slot, calibrated on --calibrate chunks that are left out of the evaluation.
  measured INR = 10 log10(10^((estimate - thermal) / 10) - 1)
The slot uses the NRx trained with interference if its measured INR at the first transmission is at least theta.  theta is
set on the calibration chunks (the value with the fewest retransmissions there) and the rest is evaluated.
usage: selector_estimate.py PUB TRAINED NOISE OUT.json [--calibrate 4]      (run names under results/)"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harq_stats  # noqa: E402

R = Path(__file__).resolve().parents[2] / "results"
p = argparse.ArgumentParser()
p.add_argument("pub"); p.add_argument("trained"); p.add_argument("noise"); p.add_argument("out")
p.add_argument("--calibrate", type=int, default=4)
a = p.parse_args()


def key(corr, gain):
    return [c.tobytes() + g.tobytes() for c, g in zip(corr, gain)]


parts = []
for f in sorted((R / a.pub).glob("c*.npz"), key=lambda f: int(f.stem[1:])):
    k = int(f.stem[1:])
    t, n = R / a.trained / f.name, R / a.noise / f"m14_c{k}.npz"
    if not (t.exists() and n.exists()):
        continue
    gp, point, corr, _, gain, total, _ = harq_stats.load([f])
    gt, _, corr_t, _, gain_t, _, _ = harq_stats.load([t])
    z = np.load(n)
    at = {x: i for i, x in enumerate(key(corr_t, gain_t))}
    an = {x: i for i, x in enumerate(key(z["corr"], z["gain"]))}
    ks = key(corr, gain)
    missing = sum(x not in an for x in ks)
    assert missing == 0, f"chunk {k}: {missing} slots were not generated again identically"
    it, iz = np.array([at[x] for x in ks]), np.array([an[x] for x in ks])
    parts.append({"k": np.full(len(ks), k), "point": point, "corr": corr, "inr": z["inr"][iz], "noise": z["noise_db"][iz, 0],
                  "gp": gp, "gt": {m: v[it] for m, v in gt.items()}})
cat = lambda f: np.concatenate([f(x) for x in parts])
k, point, corr, inr, noise = cat(lambda x: x["k"]), cat(lambda x: x["point"]), cat(lambda x: x["corr"]), cat(lambda x: x["inr"]), cat(lambda x: x["noise"])
gp = {m: cat(lambda x: x["gp"][m]) for m in parts[0]["gp"]}
gt = {m: cat(lambda x: x["gt"][m]) for m in parts[0]["gt"]}
true = np.where(np.isnan(inr), -np.inf, inr)
rise = np.where(np.isnan(inr), 0.0, 10 * np.log10(1 + 10 ** (np.nan_to_num(inr) / 10)))
cal = np.isin(k, sorted(set(k.tolist()))[:a.calibrate])
# thermal noise of the slot: its Eb/No is point + rise at a fixed mean signal, so the thermal noise is const - point - rise
const = float(np.median((noise + point + rise)[cal & np.isnan(inr)]))
thermal = const - point - rise
ratio = 10 ** ((noise - thermal) / 10) - 1
meas = np.where(ratio > 1e-3, 10 * np.log10(np.maximum(ratio, 1e-3)), -30.0)


def run(sel, use):
    g = {m: (np.where(use[:, None], gt[m], gp[m]) if m.startswith("nrx_") else gp[m])[sel] for m in gp}
    r = harq_stats.report(g, point[sel], corr[sel], total)["all"]
    return r["ai_and_ran"]["resends_per_100"], r["ours"]["resends_per_100"]


grid = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
sweep = {t: run(cal, meas >= t)[1] for t in grid}
theta = min(sweep, key=lambda t: (round(sweep[t], 6), abs(t)))
ev = ~cal
conv, sel_meas = run(ev, meas >= theta)
row = {"slots": int(ev.sum()), "theta_db": theta, "theta_sweep_on_calibration": {str(t): v for t, v in sweep.items()},
       "conventional": conv, "selector_measured": sel_meas, "selector_true": run(ev, true >= 0)[1],
       "published": run(ev, np.zeros(len(k), bool))[1], "trained": run(ev, np.ones(len(k), bool))[1]}
both = {m: (gp[m] | gt[m]) if m.startswith("nrx_") else gp[m] for m in gp}
r = harq_stats.report({m: v[ev] for m, v in both.items()}, point[ev], corr[ev], total)["all"]
row["better_per_tb"] = r["ours"]["resends_per_100"]
wrong = (meas >= theta) != (true >= theta)
row["wrong_choice_pct"] = 100 * float(wrong[ev].mean())
fin = np.isfinite(true) & (true > 0)
row["measured_minus_true_db"] = [float(x) for x in np.percentile((meas - true)[fin], [5, 50, 95])]
row["measured_without_interference_db"] = [float(x) for x in np.percentile(meas[np.isnan(inr)], [50, 95, 99])]
row["reduction"] = {m: conv / row[m] for m in ("selector_measured", "selector_true", "published", "trained", "better_per_tb")}
Path(a.out).write_text(json.dumps(row, indent=1))
print(json.dumps(row, indent=1))

#!/usr/bin/env python3
"""E1 summary: the closed-loop runs (src/runtime/harq/runs.py, results/e1/*.json) into results/e1/summary.json.

For every set, GPUs, cells and scheme (mean, minimum and maximum over the seeds): retransmissions per 100 TBs, lost TBs, late
L1 results, throughput (delivered bits per uplink slot of a user), the failed TBs delivered within each time, and the multiples
of Conventional in the same run conditions (same cells and seeds, the same TBs in every scheme).  `behind_pp` is the largest
shortfall, over every delivery time, of the share of the failed TBs delivered against Conventional.
usage: e1_summary.py [--set macro]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "results/e1"
p = argparse.ArgumentParser()
p.add_argument("--set", default="macro")
p.add_argument("--print", action="store_true", dest="show")
p.add_argument("--profile", action="store_true", help="only the profiling runs (seed 9), into summary_profile.json")
a = p.parse_args()
PAT = re.compile(a.set + r"_(conventional|ai_for_ran|full|select|granted)(?:_((?:it|pub|ici|sel)\do?))?_g(\d)c(\d+)(?:_snr([\d.]+)t([\d.]+))?(?:_L([\d.]+))?(?:_([a-z]\w*))?_s(\d+)\.json$")


def delivered(f):
    """Delivery times (ms, inf if lost) of the TBs whose first transmission failed, in the measured part of a run."""
    cfg = json.loads(f.read_text())["config"]
    tb = np.load(str(f)[:-5] + "_work/records.npz")["tbs"]
    tail = cfg["periods"] - int(np.ceil(60 / cfg["period_ms"]))
    sel = (tb[:, 1] >= cfg["warmup"]) & (tb[:, 1] < tail) & (tb[:, 8] > 0)
    return np.sort(np.where(tb[sel, 6] < 0, np.inf, tb[sel, 6]))


runs = {}
for f in sorted(R.glob(f"{a.set}_*_s*.json")):
    m = PAT.match(f.name)
    if not m:
        continue
    scheme, eng, g, c, snr, tgt, lead, tag, seed = m.groups()
    if (seed == "9") != a.profile or tag == "pre":
        continue
    key = (int(g), int(c), snr, tgt, lead or "3.5", tag or "")
    runs.setdefault(key, {}).setdefault((scheme, eng or ""), {})[int(seed)] = f
out = {}
at = np.arange(0, 60.01, 0.05)
share = lambda d: np.searchsorted(d, at, side="right") / max(1, len(d)) * 100
for key, schemes in sorted(runs.items(), key=str):
    g, c, snr, tgt, lead, tag = key
    name = f"g{g}c{c}" + (f"_snr{snr}t{tgt}" if snr else "") + (f"_L{lead}" if lead != "3.5" else "")
    base_tag = runs.get((g, c, snr, tgt, lead, ""), {})
    conv = {**base_tag.get(("conventional", ""), {}), **schemes.get(("conventional", ""), {})}
    for (scheme, eng), files in schemes.items():
        s = {k: json.loads(f.read_text())["summary"] for k, f in files.items()}
        row = {"seeds": sorted(s)}
        for k in ("first_fail_pct", "retx_per_100", "lost_pct", "goodput_bits_per_slot", "l1_late_pct", "l1_late3_pct", "gpu_busy_pct", "mean_mcs_index", "slots_with_failure_pct", "recovered_pct", "not_run_pct"):
            v = [x[k] for x in s.values() if k in x]
            if v:
                row[k] = {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}
        v = [x["recovery_ms"] for x in s.values() if x.get("recovery_ms")]
        if v:                                    # the recovery path: median and 99th percentile, mean over the seeds
            row["recovery_ms"] = [float(x) for x in np.mean(v, axis=0)]
        both = sorted(set(s) & set(conv))
        if both:
            cs = {k: json.loads(conv[k].read_text())["summary"] for k in both}
            row["retx_cut"] = float(np.sum([cs[k]["retx_per_100"] for k in both]) / max(1e-9, np.sum([s[k]["retx_per_100"] for k in both])))
            row["lost_cut"] = float(np.sum([cs[k]["lost_pct"] for k in both]) / max(1e-9, np.sum([s[k]["lost_pct"] for k in both])))
            gains = [s[k]["goodput_bits_per_slot"] / cs[k]["goodput_bits_per_slot"] for k in both]
            row["goodput_gain"] = {"mean": float(np.mean(gains)), "min": float(min(gains)), "max": float(max(gains))}
            d = np.sort(np.concatenate([delivered(files[k]) for k in both])); d0 = np.sort(np.concatenate([delivered(conv[k]) for k in both]))
            diff = share(d) - share(d0)
            row["behind_pp"] = float(-diff.min()); row["behind_at_ms"] = float(at[int(diff.argmin())]); row["ahead_pp"] = float(diff.max())
            row["delivered_pct_of_failed"] = {f"{t:g}": float(share(d)[int(round(t / 0.05))]) for t in (7.4, 9, 10, 12, 15, 20, 30, 50)}
            row["median_delivery_ms"] = float(np.percentile(np.where(np.isfinite(d), d, 1e9), 50))
        ag = np.sum([x["agree"] for x in s.values()], axis=0)
        row["agree"] = [int(x) for x in ag]
        out.setdefault(name + (f"_{tag}" if tag else ""), {})[scheme + (f"_{eng}" if eng else "")] = row
(R / ("summary_profile.json" if a.profile else f"summary_{a.set}.json")).write_text(json.dumps(out, indent=1))
if a.show:
    for n, r in out.items():
        for s, v in r.items():
            print(f"{n:18s} {s:14s} seeds {len(v['seeds'])} fail {v['first_fail_pct']['mean']:5.1f} retx {v['retx_per_100']['mean']:5.2f} ({v.get('retx_cut', 0):.2f}x) "
                  f"lost {v['lost_pct']['mean']:.2f} ({v.get('lost_cut', 0):.2f}x) thr {v.get('goodput_gain', {}).get('mean', 0):.3f}x late L1 {v['l1_late_pct']['mean']:.3f}% "
                  f"behind {v.get('behind_pp', 0):.1f} pp at {v.get('behind_at_ms', 0):.1f} ms busy {v.get('gpu_busy_pct', {}).get('mean', 0):.0f}% agree {v['agree'][1]}/{v['agree'][0]}")

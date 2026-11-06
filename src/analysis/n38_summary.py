#!/usr/bin/env python3
"""N38 summary: the published large NRx for two users with 4-8 iterations on the server of Figure 14 (four GPUs, 4-24
cells, seed 1, the rejection at the L1 result).  Eight iterations are the runs of Figure 14 (seed 1); fewer iterations
are exp/n38_two_user_iters.sh, each with the bound of its own path.  Per iteration count: engine time, decoded share of
the conventional failures on the slots of Figure 14 (bench_rescue), runtime path (one cell on one GPU), bound, and per
cells the failed TBs recovered on time (mean over seeds 1-3) and the lowest L1 on time.  Writes results/n38/summary.json and summary.txt.
usage: python3 src/analysis/n38_summary.py"""
import glob
import json
import math
import re

import numpy as np

RAW = "/pscratch/sd/s/sgkim/kcj/airan_cloudlab/results/backstop_slot/raw"
ARR = "arrivalpred{}arrivalmargin015"
CELLS = (4, 8, 12, 16, 20, 24)


def latest(pattern):
    files = sorted(glob.glob(f"{RAW}/{pattern}_j*.json"), key=lambda f: int(re.search(r"_j(\d+)\.json", f).group(1)))
    return files[-1] if files else None


def path(pattern):
    t = []
    for d in glob.glob(f"{RAW}/{pattern}_rescue_none_j*_work"):
        for f in glob.glob(d + "/lane*.json"):
            r = np.array(json.load(open(f))["records"], dtype=float)
            if len(r):
                t.append((r[:, 3] - r[:, 2]) / 1e6)
    return np.concatenate(t) if t else np.array([])


eng = {int(m.group(1)): float(m.group(2)) for m in
       (re.match(r"it(\d) mean_ms ([\d.]+)", l) for l in open("results/n38/engines.txt")) if m}
resc = json.load(open("results/n38/rescue_u2.json"))
rescued = {e["iterations"]: e["rescued_pct_of_failed"] for e in resc["engines"].values()}
out, txt = {}, ["N38: two users, iterations | engine ms | decoded % of conventional failures | path median/p99 | bound | "
                "recovered on time % (L1 on time %) at 4/8/12/16/20/24 cells"]
for it in (8, 7, 6, 5, 4):
    if it == 8:
        t = path("rec16allb68d110_f35s*_c1")
        bound, pred = 6.8, "60"
        tag = "rec16allb68g4d110_f35" + ARR.format(pred) + "s{s}_c{c}_rescue_none"
    else:
        t = path(f"rec16allb68d110_f35i{it}s1_c1")
        if not t.size:
            continue
        bound = math.ceil((np.percentile(t, 99) + 0.9) * 10 - 1e-9) / 10
        pred = f"{math.ceil(np.median(t) * 10 - 1e-9) / 10:.1f}".replace(".", "")
        tag = f"rec16allb{str(bound).replace('.', '')}g4d110_f35" + ARR.format(pred) + f"i{it}s{{s}}_c{{c}}_rescue_none"
    loads = {}
    for c in CELLS:
        seeds = {}
        for sd in (1, 2, 3):                     # seeds 1-3 of every iteration count (Figure 14 also has seed 4)
            f = latest(tag.format(s=sd, c=c))
            if not f:
                continue
            a = json.load(open(f))["all"]
            fails = round(a["tbs"] * (1 - a["conv_crc_pass"]))
            seeds[str(sd)] = {"l1_on_time_pct": 100 * (1 - a["late_tbs"] / a["tbs"]), "failed": fails,
                              "recovered_pct": 100 * a.get("nrx_rescues_on_time", 0) / max(1, fails),
                              "recovered": a.get("nrx_rescues_on_time", 0), "file": f.split("/")[-1]}
        if not seeds:
            continue
        loads[str(c)] = {"seeds": seeds, "recovered_pct": float(np.mean([r["recovered_pct"] for r in seeds.values()])),
                         "l1_on_time_pct": float(min(r["l1_on_time_pct"] for r in seeds.values())), "n_seeds": len(seeds)}
    out[str(it)] = {"iterations": it, "engine_ms": eng.get(it), "decoded_pct": rescued.get(it),
                    "path_median_ms": float(np.median(t)), "path_p99_ms": float(np.percentile(t, 99)), "bound_ms": bound,
                    "load": loads}
    txt.append(f"  {it} | {eng.get(it, 0):5.2f} | {rescued.get(it, 0):5.1f} | {np.median(t):5.2f}/{np.percentile(t, 99):5.2f} | "
               f"{bound:4.1f} | " + "  ".join(f"{loads[str(c)]['recovered_pct']:5.1f} ({loads[str(c)]['l1_on_time_pct']:6.2f}, {loads[str(c)]['n_seeds']}s)"
                                             if str(c) in loads else "   -  " for c in CELLS))
json.dump(out, open("results/n38/summary.json", "w"), indent=1)
open("results/n38/summary.txt", "w").write("\n".join(txt) + "\n")
print("\n".join(txt))

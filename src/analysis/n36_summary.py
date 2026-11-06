#!/usr/bin/env python3
"""N36 summary: the large NRx for 3-4 users with fewer iterations (exp/n36_iter_engines.sh, exp/n36_iter_rescue.sh,
exp/n36_iter_runtime.sh) into results/n36/summary.json and summary.txt.  Per user count and iteration count: the engine
time (trtexec), the failed TBs of the conventional L1 that the NRx decodes on the 256 slots of N35 and the recovery path
alone (bench_rescue), the recovery path in the runtime with one cell on one GPU, the bound the controller then assumes,
and the runs on four GPUs with 4/8/12 cells (L1 on time, recovered on time).  Eight iterations come from N32 and N35.
usage: python3 src/analysis/n36_summary.py"""
import glob
import json
import math
import re

import numpy as np

RAW = "/pscratch/sd/s/sgkim/kcj/airan_cloudlab/results/backstop_slot/raw"


def lane_times(pattern):
    t = []
    for d in sorted(glob.glob(f"{RAW}/{pattern}_rescue_none_j*_work")):
        for f in glob.glob(d + "/lane*.json"):
            r = np.array(json.load(open(f))["records"], dtype=float)
            if len(r):
                t.append((r[:, 3] - r[:, 2]) / 1e6)
    return np.concatenate(t) if t else np.array([])


engines = {}
for line in open("results/n36_engines.txt"):
    m = re.match(r"nrx_large_mu4_273prb_(\d)ue_it(\d) mean_ms ([\d.]+)", line)
    if m:
        engines[(int(m.group(1)), int(m.group(2)))] = float(m.group(3))
for line in open("results/n32_engines.txt"):
    m = re.match(r"r4_u(\d) mean_ms ([\d.]+)", line)
    if m:
        engines[(int(m.group(1)), 8)] = float(m.group(2))
n35 = json.load(open("results/n35/summary.json"))
out, txt = {}, ["N36 (2026-11-05): the large NRx fine-tuned for four users with fewer iterations, 4 RX, UMa 3.5 GHz, MCS 14.",
                "users it | engine ms | rescued % of conventional failures (256 slots) | path alone p99 | runtime path median/p99 | "
                "bound | 4 GPUs, 4/8/12 cells: recovered on time % (L1 on time %)"]
for n in (3, 4):
    rescue = json.load(open(f"results/n36/rescue_u{n}.json"))
    for name, e in sorted(rescue["engines"].items(), key=lambda kv: -kv[1]["iterations"]):
        it = e["iterations"]
        if it == 8:
            t = lane_times(f"rec16allb68d110_f35u{n}s*_c1")
            loads = n35["load"].get(f"{n} users Reverb", {})
            bound = {3: 9.6, 4: 12.1}[n]
        else:
            t = lane_times(f"rec16allb68d110_f35u{n}i{it}s1_c1")
            loads = {}
            if not t.size:          # no real-time run of this count: engine time and decoded TBs only
                out[f"u{n}_it{it}"] = {"users": n, "iterations": it, "engine_ms": engines.get((n, it)),
                                       "rescued_pct": e["rescued_pct_of_failed"], "conv_failed": rescue["conv_failed"],
                                       "path_alone_p99_ms": e["path_ms_p99"], "load": {}}
                txt.append(f"  {n} {it} | {engines.get((n, it)) or 0:5.2f} | {e['rescued_pct_of_failed']:5.1f} | "
                           f"{e['path_ms_p99']:5.2f} | (no real-time run)")
                continue
            bound = math.ceil((np.percentile(t, 99) + 0.9) * 10 - 1e-9) / 10
            seeds = {}
            for f in glob.glob(f"{RAW}/rec16allb{str(bound).replace('.', '')}g4d110_f35*u{n}i{it}s[123]_c*_rescue_none_j*.json"):
                a = json.load(open(f))["all"]
                fails = round(a["tbs"] * (1 - a["conv_crc_pass"]))
                c, sd = re.search(r"_c(\d+)_", f).group(1), re.search(r"i\ds(\d)_c", f).group(1)
                seeds.setdefault(c, {})[sd] = {
                    "l1_on_time_pct": 100 * (1 - a["late_tbs"] / a["tbs"]), "failed": fails,
                    "recovered_pct": 100 * a.get("nrx_rescues_on_time", 0) / max(1, fails),
                    "runs": a.get("nrx_runs", 0), "late": a.get("nrx_late", 0), "file": f.split("/")[-1]}
            for c, ss in seeds.items():      # mean over the seeds of the count (seed 1; seeds 2-3 for five iterations)
                loads[c] = {"seeds": ss, "n_seeds": len(ss), "l1_on_time_pct": min(r["l1_on_time_pct"] for r in ss.values()),
                            "recovered_pct": float(np.mean([r["recovered_pct"] for r in ss.values()])),
                            "runs": int(sum(r["runs"] for r in ss.values())), "late": int(sum(r["late"] for r in ss.values()))}
        row = {"users": n, "iterations": it, "engine_ms": engines.get((n, it)), "rescued_pct": e["rescued_pct_of_failed"],
               "conv_failed": rescue["conv_failed"], "path_alone_p99_ms": e["path_ms_p99"],
               "path_median_ms": float(np.median(t)), "path_p99_ms": float(np.percentile(t, 99)), "path_runs": int(t.size),
               "bound_ms": bound, "latest_start_ms": round(11.0 - bound, 1), "load": loads}
        out[f"u{n}_it{it}"] = row
        ld = "  ".join(f"{loads[c]['recovered_pct']:5.1f} ({loads[c]['l1_on_time_pct']:6.2f})" for c in ("4", "8", "12") if c in loads)
        txt.append(f"  {n} {it} | {row['engine_ms'] or 0:5.2f} | {row['rescued_pct']:5.1f} | {row['path_alone_p99_ms']:5.2f} | "
                   f"{row['path_median_ms']:5.2f}/{row['path_p99_ms']:5.2f} | {bound:4.1f} | {ld}")
only = {}                                     # the L1 alone with four users, seeds 1-3 (N35 seed 1, exp/n36_seeds.sh)
for f in glob.glob(f"{RAW}/rec16offb68g4d110_f35u4s[123]_c*_off_none_j*.json"):
    a = json.load(open(f))["all"]
    only.setdefault(re.search(r"_c(\d+)_", f).group(1), {})[re.search(r"u4s(\d)_c", f).group(1)] = 100 * (1 - a["late_tbs"] / a["tbs"])
out["u4_l1_only"] = {c: {"seeds": ss, "l1_on_time_pct": min(ss.values())} for c, ss in only.items()}
json.dump(out, open("results/n36/summary.json", "w"), indent=1)
open("results/n36/summary.txt", "w").write("\n".join(txt) + "\n")
print("\n".join(txt))

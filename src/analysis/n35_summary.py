#!/usr/bin/env python3
"""N35 summary: the real-time runs with 3 and 4 users per cell (exp/n35_users_runtime.sh, job 60883156) and the L1
benchmark (src/runtime/users/bench_l1.py) into results/n35/summary.txt, and the numbers that paper_numbers.py reads into
results/n35/summary.json: the recovery path of each user count (one cell on one GPU) and the runs on four GPUs (L1 on
time, failed TBs, recovered on time) by tag.   usage: python3 src/analysis/n35_summary.py"""
import glob
import json
import re

import numpy as np

RAW = "/pscratch/sd/s/sgkim/kcj/airan_cloudlab/results/backstop_slot/raw"
JOB = "j60883156"


def path(tag):
    t = []
    for d in sorted(glob.glob(f"{RAW}/{tag}_rescue_none_j*_work")):
        for f in glob.glob(d + "/lane*.json"):
            r = np.array(json.load(open(f))["records"], dtype=float)
            if len(r):
                t.append((r[:, 3] - r[:, 2]) / 1e6)
    return np.concatenate(t)


def cells_of(name):
    return int(re.search(r"_c(\d+)_", name).group(1))


def row(f):
    a = json.load(open(f))["all"]
    fails = round(a["tbs"] * (1 - a["conv_crc_pass"]))
    return a, fails


summary = {"path": {}, "load": {}}
out = ["N35 (2026-11-05): real-time runs with 3 and 4 users per cell (exp/n35_users_runtime.sh, src/runtime/users), UMa 3.5 GHz,",
       "MCS 14, 273 PRBs, 4 RX, Eb/No 6-12 dB, the NRx fine-tuned for four users (src/engines/n32), recovery deadline 11.0 ms, 6 s per run.",
       "The NRx gets the channel estimate it was trained with (y/p per pilot RE; src/runtime/users/ls_factor.py, error < 1e-7).", "",
       "Recovery path, one cell on one GPU (start of a recovery to its result; every failed TB, seeds 1-3):"]
for name, tag in (("2 users (Table 2, N16)", "rec16allb68d110_f35s*_c1"), ("3 users", "rec16allb68d110_f35u3s*_c1"),
                  ("4 users", "rec16allb68d110_f35u4s*_c1")):
    t = path(tag)
    summary["path"][name.split()[0]] = {"tag": tag, "runs": int(t.size), "median_ms": float(np.median(t)),
                                        "p99_ms": float(np.percentile(t, 99)), "max_ms": float(t.max())}
    out.append(f"  {name:24s} runs {t.size:5d}  median {np.median(t):5.2f} ms  p99 {np.percentile(t, 99):5.2f} ms  max {t.max():5.2f} ms")
out += ["", "One cell on one GPU, bound 6.8 ms: L1 on time (%), failed TBs, recovered on time, recoveries late"]
for f in sorted(glob.glob(f"{RAW}/rec16*b68d110_f35u[34]s*_c1_*_none_{JOB}.json")):
    a, fails = row(f)
    tag = re.match(r"rec16(\w+?)_c1", f.split("/")[-1]).group(1)
    out.append(f"  {tag:26s} {100 * (1 - a['late_tbs'] / a['tbs']):6.2f}  {fails:5d}  {a.get('nrx_rescues_on_time', 0):4d}  {a.get('nrx_late', 0):4d}")
out += ["", "Four GPUs, seed 1: cells, L1 on time (%), failed TBs, recovered on time (% of failed TBs), recoveries run, late",
        "  Reverb with the bound of each user count (99th percentile of the path + 0.9 ms: 3 users 9.6 ms, 4 users 12.1 ms)"]
for label, pat in (("3 users L1 only", "rec16offb68g4d110_f35u3s1"), ("3 users Reverb", "rec16allb96g4*u3s1"),
                   ("4 users L1 only", "rec16offb68g4d110_f35u4s1"), ("4 users Reverb", "rec16allb121g4*u4s1"),
                   ("3 users Reverb, bound 6.8", "rec16allb68g4*u3s1"), ("4 users Reverb, bound 6.8", "rec16allb68g4*u4s1")):
    for f in sorted(glob.glob(f"{RAW}/{pat}_c*_none_{JOB}.json"), key=cells_of):
        a, fails = row(f)
        summary["load"].setdefault(label, {})[str(cells_of(f))] = {
            "file": f.split("/")[-1], "l1_on_time_pct": 100 * (1 - a["late_tbs"] / a["tbs"]), "failed": fails,
            "recovered_pct": 100 * a.get("nrx_rescues_on_time", 0) / max(1, fails), "runs": a.get("nrx_runs", 0),
            "late": a.get("nrx_late", 0)}
        out.append(f"  {label:26s} {cells_of(f):3d}  {100 * (1 - a['late_tbs'] / a['tbs']):6.2f}  {fails:6d}  "
                   f"{100 * a.get('nrx_rescues_on_time', 0) / max(1, fails):5.1f}  {a.get('nrx_runs', 0):5d}  {a.get('nrx_late', 0):5d}")
out += ["", "L1 alone (src/runtime/users/bench_l1.py, 2000 back-to-back calls on one GPU, per call):",
        "  2/3/4 users, slots as separate arrays: p99 0.81/0.83/0.85 ms; on the runtime's GPU ring: p99 0.81/3.43/0.86 ms,",
        "  calls over 2.5 ms 0/142/0 (a rerun with times saved, results/n35_bench_l1_u3.npz: 187, in runs of up to ~30",
        "  consecutive calls, on any slot). The L1 of three users on the runtime's ring slows in bursts that do not follow the",
        "  slot data; two and four users do not."]
open("results/n35/summary.txt", "w").write("\n".join(out) + "\n")
json.dump(summary, open("results/n35/summary.json", "w"), indent=1)
print("\n".join(out))

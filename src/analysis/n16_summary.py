#!/usr/bin/env python3
"""N16 summary: collects the slot-runtime results of exp/n16_runtime.sh (airan_cloudlab/results/backstop_slot/raw,
tags rec16<policy>s<seed>) into results/n16/summary.json and a table.  Per run: L1 blocks past 4.0 ms, L1 finish time
(p50/p99/p99.9), failed blocks, recovery candidates started / dropped, recoveries on time (CRC and payload right within
11.5 ms), the recovery finish time, and recoveries on time per failed block (the share of failures the server turns
into delivered blocks before the resend; with one cell this is the receiver's own recovery rate).
usage: n16_summary.py [RAW_DIR]"""
import glob
import json
import os
import re
import sys

raw = sys.argv[1] if len(sys.argv) > 1 else "/pscratch/sd/s/sgkim/kcj/airan_cloudlab/results/backstop_slot/raw"
rows = []
for f in sorted(glob.glob(f"{raw}/rec16*_c*_*_none_j*.json")):
    m = re.match(r"rec16(\w+?)s(\d+)_c(\d+)_\w+_none_j(\d+)\.json", os.path.basename(f))
    if not m:
        continue
    a = json.load(open(f))["all"]
    reasons = a.get("nrx_start_reasons", {})
    fails = round(a["tbs"] * (1 - a["conv_crc_pass"]))
    d, n = a.get("conv_done_ms", {}), a.get("nrx_done_ms", {})
    rows.append({"policy": m.group(1), "seed": int(m.group(2)), "cells": int(m.group(3)), "job": int(m.group(4)),
                 "tbs": a["tbs"], "l1_late_pct": 100 * a["late_tbs"] / a["tbs"],
                 "l1_done_ms": {k: d.get(k) for k in ("p50", "p99", "p999")}, "failed": fails,
                 "nrx_runs": a.get("nrx_runs", 0), "dropped": reasons.get("dropped", 0), "skipped": reasons.get("skipped", 0),
                 "rescues_on_time": a.get("nrx_rescues_on_time", 0), "nrx_late": a.get("nrx_late", 0),
                 "nrx_done_ms": {k: n.get(k) for k in ("p50", "p99", "p999")} if n else None,
                 "rescued_per_failure_pct": 100 * a.get("nrx_rescues_on_time", 0) / max(1, fails),
                 "false_crc_pass": a.get("false_crc_pass", 0)})
rows.sort(key=lambda r: (r["policy"], r["seed"], r["cells"]))
os.makedirs("results/n16", exist_ok=True)
json.dump(rows, open("results/n16/summary.json", "w"), indent=1)
print(f"{'policy':6} {'seed':>4} {'cells':>5} {'L1 late %':>9} {'L1 p99.9':>8} {'failed':>7} {'runs':>6} {'dropped':>7} "
      f"{'on time':>7} {'rescued/fail %':>14} {'NRx p99 ms':>10}")
for r in rows:
    p99 = r["nrx_done_ms"]["p99"] if r["nrx_done_ms"] else None
    print(f"{r['policy']:6} {r['seed']:>4} {r['cells']:>5} {r['l1_late_pct']:>9.3f} {r['l1_done_ms']['p999'] or 0:>8.2f} "
          f"{r['failed']:>7} {r['nrx_runs']:>6} {r['dropped']:>7} {r['rescues_on_time']:>7} {r['rescued_per_failure_pct']:>14.1f} "
          f"{p99 if p99 is not None else float('nan'):>10.2f}")

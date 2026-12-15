#!/usr/bin/env python3
"""HARQ state in the closed-loop runs of Section 5.4 (set macro, four GPUs, every seed), for Section 4.1: the HARQ processes of a user
that are in use at once, and the recoveries that end after the recovery deadline (the timer sends their grants).
A process is in use from the first transmission of a TB until its delivery, a lost TB until 15 ms after its last transmission
(the latest retransmission slot), which counts a process longer than the base station needs it.
writes results/e1/harq_state.json"""
import glob
import json
import re

import numpy as np

out = {}
for f in sorted(glob.glob("results/e1/macro_*_g4c*_s[1-8].json")):
    m = re.match(r"results/e1/macro_(conventional|full|select)(?:_it\d)?_g4c(\d+)_s\d\.json$", f)
    if not m:
        continue
    d = json.load(open(f))
    cfg, s = d["config"], d["summary"]
    if cfg.get("order", "value") != "value" or (cfg["scheme"] == "reverb" and not cfg.get("pipeline")):
        continue
    tb, per = np.load(f[:-5] + "_work/records.npz")["tbs"], cfg["period_ms"]
    start = tb[:, 1] * per
    end = start + np.where(tb[:, 6] >= 0, np.maximum(tb[:, 6], 0.5), tb[:, 5] * 15.0)
    t = np.arange(cfg["warmup"], cfg["periods"] - 40) * per
    most = 0
    for c in range(cfg["cells"]):
        for u in (0, 1):
            k = (tb[:, 0] == c) & (tb[:, 2] == u)
            most = max(most, int((np.searchsorted(np.sort(start[k]), t, side="right") - np.searchsorted(np.sort(end[k]), t, side="left")).max()))
    row = out.setdefault(m.group(1), {"processes_max": 0, "late_pct_of_runs_max": 0.0, "result_p99_max_ms": 0.0, "runs": 0})
    row["runs"] += 1
    row["processes_max"] = max(row["processes_max"], most)
    if "on_time_pct_of_runs" in s:
        row["late_pct_of_runs_max"] = max(row["late_pct_of_runs_max"], 100 - s["on_time_pct_of_runs"])
        row["result_p99_max_ms"] = max(row["result_p99_max_ms"], s["result_ms"][2])
json.dump(out, open("results/e1/harq_state.json", "w"), indent=1)
print(json.dumps(out))

#!/usr/bin/env python3
"""Checks of the closed-loop runs asked for in review 30, written to results/e1/checks.json:
  interval    start-to-start time of two inferences on one GPU when the next one was ready, against the inference time
  last        share of the recoveries in time that belong to the last transmission (they avoid a loss, not a retransmission)
  spread      range of the retransmissions over the seeds, and whether Reverb is better than a variant in every run
  select      Selective Wait with the order by the waiting TBs against the order by all failed TBs"""
import glob
import json
import re
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "results/e1"
PROFILE = json.loads((R / "profile.json").read_text())["g4"]
CELLS = (4, 8, 12, 16, 20, 24)
out = {}


def files(scheme, c, tag=""):
    it = "" if scheme in ("conventional", "ai_for_ran") else "_" + PROFILE[str(c)]
    return sorted(glob.glob(str(R / f"macro_{scheme}{it}_g4c{c}{tag}_s[1-8].json")))


def summary(f):
    return json.loads(Path(f).read_text())["summary"]


iv = {}
for c in CELLS:
    d = []
    for f in files("full", c):
        cfg = json.loads(Path(f).read_text())["config"]
        r = np.load(f[:-5] + "_work/lanes.npy")                     # cell, period, start, done, mask, level, pos, inference start, inference end
        gpu = {}
        for l in range(cfg["lanes"]):
            gpu.setdefault(cfg["lane_gpu"][l], []).append(l)
        n = len(r); cut = [0]                                       # lanes.npy is the concatenation of the lanes, each sorted in time
        for i in range(1, n):
            if r[i, 2] < r[i - 1, 2]:
                cut.append(i)
        cut.append(n)
        parts = [r[a:b] for a, b in zip(cut[:-1], cut[1:])]
        if len(parts) != cfg["lanes"]:
            continue
        for ls in gpu.values():
            x = np.concatenate([parts[l] for l in ls]); x = x[np.argsort(x[:, 7])]
            busy = x[1:, 2] < x[:-1, 8]                             # the next recovery had started (copy) before this inference ended
            d.append(np.column_stack([(x[1:, 7] - x[:-1, 7])[busy], (x[:-1, 8] - x[:-1, 7])[busy], (x[:-1, 3] - x[:-1, 2])[busy]]))
    d = np.concatenate(d) / 1e6
    iv[c] = {"pairs": len(d), "interval_ms": float(np.median(d[:, 0])), "inference_ms": float(np.median(d[:, 1])), "recovery_ms": float(np.median(d[:, 2]))}
out["interval"] = iv

last = {}
for c in CELLS:
    a = b = 0
    for f in files("full", c):
        tb = np.load(f[:-5] + "_work/records.npz")["tbs"]
        # columns: cell, first period, user, row, mcs, transmissions, delivery (ms), state, failed at the first transmission, ..., recoveries that ran
        tx, ok, nrec = tb[:, 5], tb[:, 6] >= 0, tb[:, 11]
        rec = ok & (nrec > 0)
        a += int((rec & (tx == 4)).sum()); b += int(rec.sum())
    last[c] = 100 * a / b
out["last_pct_of_tbs_with_a_recovery_at_most"] = last

spread = {}
for c in CELLS:
    v = np.array([summary(f)["retx_per_100"] for f in files("full", c)])
    q = np.array([summary(f)["retx_per_100"] for f in files("conventional", c)])
    spread[c] = {"reverb": v.tolist(), "conventional": q.tolist(), "range_pct": 100 * float((v.max() - v.min()) / v.mean())}
    for tag in ("_latest", "_fifo", "_local", "_latereject", "_nopipe", "_two", "_arrival"):
        w = {re.search(r"_s(\d)\.json", f).group(1): summary(f)["retx_per_100"] for f in files("full", c, tag)}
        own = {re.search(r"_s(\d)\.json", f).group(1): summary(f)["retx_per_100"] for f in files("full", c)}
        k = sorted(set(w) & set(own))
        if k:
            spread[c][tag[1:]] = [round(100 * (1 - own[s] / w[s]), 1) for s in k]
out["spread"] = spread

sel = {}
for c in (8, 16, 24):
    x = {re.search(r"_s(\d)\.json", f).group(1): summary(f) for f in files("select", c)}
    y = {re.search(r"_s(\d)\.json", f).group(1): summary(f) for f in files("select", c, "_allv")}
    k = sorted(set(x) & set(y))
    if k:
        sel[c] = {"waiting": [x[s]["retx_per_100"] for s in k], "all": [y[s]["retx_per_100"] for s in k],
                  "ten_ms": [[round(x[s]["delivered_pct_of_failed"]["10"], 1), round(y[s]["delivered_pct_of_failed"]["10"], 1)] for s in k]}
out["select"] = sel
(R / "checks.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k); [print("  ", a, b) for a, b in v.items()]

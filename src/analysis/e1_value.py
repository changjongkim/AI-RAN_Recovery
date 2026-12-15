#!/usr/bin/env python3
"""Expected number of TBs that the recovery of a slot decodes, from the L1 result (the order of Recovery Scheduler, E1).

For every failed TB the base station knows three things when the L1 result arrives: whether every code block failed, whether
the other TB of the same pair failed too, and whether the earlier recoveries of the TB ran.  This script measures the share
of the failed TBs that the recovery decodes for each of these cases on slots that the evaluation does not use.
  value[kind][every][pair]   kind 0: first transmission; 1: a retransmission, every earlier recovery ran (and failed);
                             2: a retransmission, an earlier recovery was rejected.   every: all code blocks failed.
                             pair 0: the other TB of the pair passed, 1: it failed too, 2: the slot holds TBs of two pairs
A case with fewer than --min TBs takes the mean over `pair`.
usage: e1_value.py --set macro --evaluation 8192 [--mcs 14] [--engine it8]      writes results/e1/value_<set>.json"""
import argparse
import json
from pathlib import Path

import numpy as np

REC = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("--set", default="macro")
p.add_argument("--evaluation", type=int, required=True, help="slots of the evaluation (the first ones); the rest are for profiling")
p.add_argument("--mcs", default="14")
p.add_argument("--engine", default="it8")
p.add_argument("--min", type=int, default=25)
p.add_argument("--all-for-profile", action="store_true", help="take the value table of --copy instead of measuring")
p.add_argument("--copy", default="")
p.add_argument("--suffix", default="", help="value_<set><suffix>.json, e.g. _it5 for the table of five iterations")
a = p.parse_args()
out = REC / "results/e1" / f"value_{a.set}{a.suffix}.json"
if a.copy:
    d = json.loads((REC / "results/e1" / f"value_{a.copy}.json").read_text())
    z = np.load(REC / "data/e1" / a.set / f"table_m{a.mcs.split(',')[0]}.npz")
    d["evaluation_rows"] = [0, len(z["point"])]
    d["copied_from"] = a.copy
    out.write_text(json.dumps(d, indent=1))
    print("copied", d["value"])
    raise SystemExit
acc = {}


def other(x):
    """For every TB: another TB of the same slot is in the set x too (with two users, the other TB of the pair)."""
    return ((x.sum(axis=1, keepdims=True) - x) > 0).astype(int)


def add(kind, sel, every, pair, ok):
    for e in (0, 1):
        for q in (0, 1):
            m = sel & (every == e) & (pair == q)
            n, k = acc.get((kind, e, q), (0, 0))
            acc[(kind, e, q)] = (n + int(m.sum()), k + int(ok[m].sum()))


for m in a.mcs.split(","):
    z = np.load(REC / "data/e1" / a.set / f"table_m{m}.npz")
    r = slice(a.evaluation, None)
    blocks = int(z["cbfail_t0"].max())
    l1 = [z["conv_t0"][r]] + [z[f"sep_c{t}"][r] for t in (1, 2, 3)]
    cb = [z["cbfail_t0"][r]] + [z[f"cbfail_c{t}"][r] for t in (1, 2, 3)]
    rec = lambda t, h: z[f"rec_{a.engine}_t{t}_h{h}"][r]
    fail = ~l1[0]
    add(0, fail, (cb[0] >= blocks).astype(int), other(fail), rec(0, 0))
    alive_l1, alive = fail, fail & ~rec(0, 0)
    for t in (1, 2, 3):
        alive_l1 = alive_l1 & ~l1[t]
        alive = alive & ~l1[t]
        every = (cb[t] >= blocks).astype(int)
        add(1, alive, every, other(alive), rec(t, (1 << t) - 1))
        add(2, alive_l1, every, other(alive_l1), rec(t, 0))
        alive = alive & ~rec(t, (1 << t) - 1)
value = [[[0.0] * 3 for _ in range(2)] for _ in range(3)]
for k in range(3):
    for e in range(2):
        n = sum(acc[(k, e, q)][0] for q in (0, 1)); c = sum(acc[(k, e, q)][1] for q in (0, 1))
        mean = c / n if n else 0.0
        for q in (0, 1):
            nn, cc = acc[(k, e, q)]
            value[k][e][q] = cc / nn if nn >= a.min else mean
        value[k][e][2] = mean
out.write_text(json.dumps({"evaluation_rows": [0, a.evaluation], "value": value, "counts": {f"{k}": v for k, v in acc.items()},
                           "engine": a.engine, "mcs": a.mcs}, indent=1))
for k, n in enumerate(("first transmission", "retransmission, earlier recoveries ran", "retransmission, an earlier one rejected")):
    print(n, {("all blocks" if e else "some blocks"): [round(x, 2) for x in value[k][e]] for e in (0, 1)}, [acc[(k, e, q)] for e in (0, 1) for q in (0, 1)])

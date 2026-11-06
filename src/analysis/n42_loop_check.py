#!/usr/bin/env python3
"""N42 check: the outer loop of the real-time runs (conv_worker.py of the runtime) on the 4x trace (n6_uma_v3h_q_f35, MCS
5-16).  Per SNR point, 6 disjoint pools of 256 slots; per pool, four cells, each on a ring of 128 slots from offset 97 x
cell, played in order (slot = period mod 128), 4,800 periods of which the first 800 are left out (as
src/analysis/n40_la_summary.py), start level 3 (MCS 8), one pointer per cell moved by both users, MCS level int(pointer),
outcomes fed back after DELAY periods, goodput = TB bits / (TBs + retransmissions / 0.95).  Variants change one rule at a
time back to the replay (src/sim/olla.py): no feedback delay, random slots of the pool instead of the ring order, the
goodput of the replay (transmissions of IR combining from the trace), the level round(pointer), the start in the middle
of the ladder, 24,000 periods (the 60 s runs), and both of the last two.  Prints the mean gain over the SNR points with one
random pool per point (5th percentile, median, 95th percentile over 20,000 draws) per target and variant.
Output: results/n42/loop_check.json and .txt.
usage: python3 src/analysis/n42_loop_check.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src/sim")
sys.path.insert(0, "src")
from olla import per_mcs   # noqa: E402

POOL, RING, CELLS, PERIODS, WARM, START, DOWN, RETX_OK = 256, 128, 4, 4800, 800, 3, 0.25, 0.95
tab = per_mcs(Path("results/n6_uma_v3h_q_f35"))
ladder = sorted(tab)
top = len(ladder) - 1
point = tab[ladder[0]]["point"]
users = 2
first = {s: np.stack([tab[m]["first"][s] for m in ladder]) for s in ("ai_and_ran", "ours")}   # level x TB
ntx = {s: np.stack([tab[m]["n_tx"][s] for m in ladder]) for s in ("ai_and_ran", "ours")}
bits = np.array([tab[m]["tb_bits"] for m in ladder], float)
total = tab[ladder[0]]["total"]
VARIANTS = {"runtime": dict(),
            "no_delay": dict(delay=0),
            "random_slots": dict(order="random"),
            "replay_metric": dict(metric="replay"),
            "round_level": dict(rounding="round"),
            "start_mid": dict(start=top / 2),
            "periods_24000": dict(periods=24000),
            "start_mid_24000": dict(start=top / 2, periods=24000)}


def cell_goodput(ring, structure, target, rng, delay=6, order="ring", metric="runtime", rounding="floor", start=START,
                 periods=PERIODS):
    up = DOWN * target / (1 - target)
    pointer, pending = float(start), {}
    got = used = 0.0
    for period in range(periods):
        fb = pending.pop(period - delay, None)
        if fb is not None:
            for ok in fb:
                pointer += up if ok else -DOWN
            pointer = min(top + 0.999, max(0.0, pointer))
        level = int(pointer) if rounding == "floor" else min(top, int(round(pointer)))
        s = ring[period % RING] if order == "ring" else ring[rng.integers(RING)]
        oks = [bool(first[structure][level, s * users + u]) for u in range(users)]
        if delay == 0:
            for ok in oks:
                pointer += up if ok else -DOWN
            pointer = min(top + 0.999, max(0.0, pointer))
        else:
            pending[period] = oks
        if period < WARM:
            continue
        for u in range(users):
            if metric == "runtime":
                got += bits[level]
                used += 1 + (0 if oks[u] else 1 / RETX_OK)
            else:
                n = int(ntx[structure][level, s * users + u])
                used += min(n, total)
                got += bits[level] if n <= total else 0
    return got / used


out, txt = {}, ["N42 loop check (2026-11-06): the real-time outer loop on pools of the 4x trace; mean gain over SNR, one pool per point"]
for target in (0.01, 0.03):
    out[str(target)] = {}
    for vname, kw in VARIANTS.items():
        per_point = {}
        for q in sorted(set(point.tolist())):
            slots = np.flatnonzero(point == q)[::users] // users
            gains = []
            for p in range(len(slots) // POOL):
                pool = slots[p * POOL:(p + 1) * POOL]
                g = {}
                for st in ("ours", "ai_and_ran"):
                    g[st] = np.mean([cell_goodput(pool[(97 * c + np.arange(RING)) % POOL], st, target,
                                                  rng=np.random.default_rng(7 + c), **kw) for c in range(CELLS)])
                gains.append(float(g["ours"] / g["ai_and_ran"]))
            per_point[str(q)] = gains
        n = min(len(v) for v in per_point.values())
        rng = np.random.default_rng(1)
        draws = np.array([np.mean([v[rng.integers(n)] for v in per_point.values()]) for _ in range(20000)])
        r = {"p5": float(np.percentile(draws, 5)), "median": float(np.median(draws)), "p95": float(np.percentile(draws, 95)),
             "mean_all_pools": float(np.mean([np.mean(v) for v in per_point.values()])), "pools": per_point}
        out[str(target)][vname] = r
        txt.append(f"target {target:.2f} {vname:13s}: mean {r['mean_all_pools']:.2f}x, one pool per point p5 {r['p5']:.2f}x, "
                   f"median {r['median']:.2f}x, p95 {r['p95']:.2f}x")
        print(txt[-1], flush=True)
out["rules"] = {"pool_slots": POOL, "ring_slots": RING, "cells": CELLS, "periods": PERIODS, "warm": WARM,
                "start_mcs": int(ladder[START]), "down": DOWN, "up_at_one_percent": DOWN * 0.01 / 0.99}
json.dump(out, open("results/n42/loop_check.json", "w"), indent=1)
open("results/n42/loop_check.txt", "w").write("\n".join(txt) + "\n")

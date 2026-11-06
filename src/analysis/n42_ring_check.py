#!/usr/bin/env python3
"""N42 check: is the lower real-time gain at a 1% target (Section 5.4) the small slot pool of the real-time runs?  The
real-time runs (exp/n40_runtime_la.sh, exp/n40_la_data.sh) draw the slots of each SNR point from a pool of 256 slots, and
each of the four cells replays a ring of 128 of them in a loop, from offset 97 x cell (make_config.py of the runtime), with
its own outer loop.  The replay (src/sim/olla.py) draws from all 1,536 slots of the 4x trace (n6_uma_v3h_q_f35, MCS
5-16).  This splits the trace of each SNR point into 6 disjoint pools of 256 slots, runs the loop of each of four cells on
its ring of a pool as the runtime, and takes the gain of a pool as the mean goodput of the four cells of Reverb over that
of the conventional receiver.  Per target (1%, 3%): the gain on all slots, the gain per pool, and the mean gain over the
SNR points with one random pool per point (as one real-time run per point), 5th percentile, median, 95th percentile over
20,000 draws; also the conventional failures at MCS 5 in a ring.  Output: results/n42/ring_check.json and .txt.
usage: python3 src/analysis/n42_ring_check.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src/sim")
sys.path.insert(0, "src")
from olla import per_mcs, simulate   # noqa: E402

POOL, RING, CELLS, STEPS, DELTA = 256, 128, 4, 20000, 0.25
tab = per_mcs(Path("results/n6_uma_v3h_q_f35"))
ladder = sorted(tab)
point = tab[ladder[0]]["point"]
users = 2
out = {"pool_slots": POOL, "ring_slots": RING, "cells": CELLS}
txt = [f"N42 pool check (2026-11-06): replay on all 1,536 slots per SNR vs pools of {POOL} slots with {CELLS} cells, each "
       f"on a ring of {RING} slots from offset 97 x cell, as the real-time runs"]


def tb_mask(slots):
    sel = np.zeros(point.size, bool)
    for u in range(users):
        sel[slots * users + u] = True
    return sel


def goodput(sel, structure, target):
    return simulate(tab, ladder, sel, structure, target, STEPS, DELTA, np.random.default_rng(5))


for target in (0.01, 0.03):
    rows = {}
    for q in sorted(set(point.tolist())):
        slots = np.flatnonzero(point == q)[::users] // users
        full = goodput(point == q, "ours", target)["goodput_bits_per_tx"] / \
            goodput(point == q, "ai_and_ran", target)["goodput_bits_per_tx"]
        pools = []
        for p in range(len(slots) // POOL):
            pool = slots[p * POOL:(p + 1) * POOL]
            ours, conv, mcs_o, mcs_c, fails = [], [], [], [], []
            for c in range(CELLS):
                ring = pool[(97 * c + np.arange(RING)) % POOL]
                sel = tb_mask(ring)
                o, a = goodput(sel, "ours", target), goodput(sel, "ai_and_ran", target)
                ours.append(o["goodput_bits_per_tx"]); conv.append(a["goodput_bits_per_tx"])
                mcs_o.append(o["mean_mcs"]); mcs_c.append(a["mean_mcs"])
                fails.append(int((~tab[ladder[0]]["first"]["ai_and_ran"][sel]).sum()))
            pools.append({"gain": float(np.mean(ours) / np.mean(conv)), "mcs_conv": float(np.mean(mcs_c)),
                          "mcs_reverb": float(np.mean(mcs_o)), "conv_fail_lowest_mcs_per_ring": float(np.mean(fails))})
        gs = [x["gain"] for x in pools]
        rows[str(q)] = {"full_gain": full, "pools": pools}
        txt.append(f"  target {target:.2f} SNR {q:g}: all slots {full:.2f}x | pools {' '.join(f'{g:.2f}' for g in gs)} "
                   f"(mean {np.mean(gs):.2f}x), MCS {np.mean([x['mcs_conv'] for x in pools]):.1f} -> "
                   f"{np.mean([x['mcs_reverb'] for x in pools]):.1f}")
    n = min(len(r["pools"]) for r in rows.values())
    rng = np.random.default_rng(1)
    draws = np.array([np.mean([r["pools"][rng.integers(n)]["gain"] for r in rows.values()]) for _ in range(20000)])
    one = {"p5": float(np.percentile(draws, 5)), "median": float(np.median(draws)), "p95": float(np.percentile(draws, 95))}
    fm = float(np.mean([r["full_gain"] for r in rows.values()]))
    fails = float(np.mean([x["conv_fail_lowest_mcs_per_ring"] for r in rows.values() for x in r["pools"]]))
    out[str(target)] = {"points": rows, "full_mean": fm, "one_pool_per_point": one, "conv_fail_lowest_mcs_per_ring": fails}
    txt.append(f"target {target:.2f}: mean over SNR, all slots {fm:.2f}x; one pool per SNR point p5 {one['p5']:.2f}x, "
               f"median {one['median']:.2f}x, p95 {one['p95']:.2f}x; conventional failures at MCS {ladder[0]} per ring "
               f"{fails:.1f}")
Path("results/n42").mkdir(exist_ok=True)
json.dump(out, open("results/n42/ring_check.json", "w"), indent=1)
open("results/n42/ring_check.txt", "w").write("\n".join(txt) + "\n")
print("\n".join(txt))

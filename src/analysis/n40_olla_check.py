#!/usr/bin/env python3
"""N40 check: is the lower real-time gain at a 1% target than in the replay (Section 5.4) the outer loop of the runtime?
The replay (src/sim/olla.py) keeps one pointer per user and draws users at random; the runtime keeps one pointer per
cell, moved by both users of each slot, at the MCS int(pointer).  This replays the traces of E5 (n6_uma_v3h_q_f35,
MCS 5-16) both ways at targets of 1% and 3% and prints the mean gain over the SNR points.
usage: python3 src/analysis/n40_olla_check.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src/sim")
sys.path.insert(0, "src")
from olla import per_mcs, simulate   # noqa: E402


def simulate_cell(tab, ladder, sel_slots, users, structure, target, steps, delta, rng):
    """One pointer per cell: each step sends one slot (both users at MCS int(pointer)), both outcomes move it."""
    x = float(ladder[len(ladder) // 2])
    up = delta * target / (1 - target)
    bits = used = 0
    mcs_sum, n = 0.0, 0
    warm = steps // 10
    for k in range(steps):
        m = int(np.clip(int(x), ladder[0], ladder[-1]))
        s = sel_slots[rng.integers(0, len(sel_slots))]
        t = tab[m]
        for u in range(users):
            i = s * users + u
            ok = bool(t["first"][structure][i])
            x = x + up if ok else x - delta
            if k >= warm:
                nt = int(t["n_tx"][structure][i])
                used += min(nt, t["total"])
                bits += t["tb_bits"] if nt <= t["total"] else 0
                mcs_sum += m
                n += 1
        x = float(np.clip(x, ladder[0], ladder[-1] + 0.999))
    return bits / max(1, used), mcs_sum / max(1, n)


tab = per_mcs(Path("results/n6_uma_v3h_q_f35"))
ladder = sorted(tab)
point = tab[ladder[0]]["point"]
users = 2
slot_point = point[::users]
for target in (0.01, 0.03):
    g_user, g_cell, m_user, m_cell = [], [], [], []
    for q in sorted(set(point.tolist())):
        sel = point == q
        a = simulate(tab, ladder, sel, "ai_and_ran", target, 20000, 0.25, np.random.default_rng(5))
        o = simulate(tab, ladder, sel, "ours", target, 20000, 0.25, np.random.default_rng(5))
        g_user.append(o["goodput_bits_per_tx"] / a["goodput_bits_per_tx"]); m_user.append((a["mean_mcs"], o["mean_mcs"]))
        slots = np.flatnonzero(slot_point == q)
        ga, ma = simulate_cell(tab, ladder, slots, users, "ai_and_ran", target, 10000, 0.25, np.random.default_rng(5))
        go, mo = simulate_cell(tab, ladder, slots, users, "ours", target, 10000, 0.25, np.random.default_rng(5))
        g_cell.append(go / ga); m_cell.append((ma, mo))
    print(f"target {target:.2f}: per-user loop gain {np.mean(g_user):.2f}x (MCS {np.mean([a for a, _ in m_user]):.1f} -> "
          f"{np.mean([o for _, o in m_user]):.1f});  per-cell loop gain {np.mean(g_cell):.2f}x (MCS "
          f"{np.mean([a for a, _ in m_cell]):.1f} -> {np.mean([o for _, o in m_cell]):.1f})")

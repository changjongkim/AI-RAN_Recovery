#!/usr/bin/env python3
"""E2 check: the slots generated again are the slots of the paper, and the decode tables agree with the stored outcomes.
usage: e2_check.py NEW OLD [MCS]      e.g. e2_check.py e2_uma_a n3_uma_v3_cb_f35"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "results"
new, old = sys.argv[1], sys.argv[2]
mcs = sys.argv[3] if len(sys.argv) > 3 else "14"
tot = {}
n = 0
for f in sorted((R / new).glob(f"m{mcs}_c*.npz")):
    k = f.stem.split("_c")[1]
    g = R / old / (f"m{mcs}_c{k}.npz" if (R / old / f"m{mcs}_c{k}.npz").exists() else f"c{k}.npz")
    if not g.exists():
        continue
    a, b = np.load(f), np.load(g)
    n += 1
    full = a["full"]
    for x, y, m in (("corr", "corr", None), ("conv_t0", "conv_t0", None), ("small_c0", "small_c0", None), ("cbfail_t0", "cbfail_t0", None),
                    ("rec_it8_t0_h0", "nrx_c0", full), ("rec_it8_t1_h1", "nrx_c1", full), ("rec_it8_t2_h3", "nrx_c2", full), ("rec_it8_t3_h7", "nrx_c3", full),
                    ("sep_c1", "sep_c1", full), ("sep_c3", "sep_c3", full), ("small_c1", "small_c1", full)):
        u, v = a[x], b[y]
        if m is not None:
            u, v = u[m], v[m]
        same = np.isclose(u, v, atol=1e-5) if u.dtype.kind == "f" else u == v
        s, c = tot.get(x, (0, 0))
        tot[x] = (s + int(same.sum()), c + same.size)
print(new, "against", old, n, "chunks")
for k, (s, c) in tot.items():
    print(f"  {k:16s} same {s}/{c} ({100 * s / max(1, c):.3f}%)")

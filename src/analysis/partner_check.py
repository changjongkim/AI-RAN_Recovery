#!/usr/bin/env python3
"""Slots in which one user retransmits and the other sends a new TB (results/e2_partner_new, gen_harq.py --partner-new) against the
traces of the closed-loop runs, in which both users retransmit (results/e2_uma_a, the same seeds: the same channels and noise).
User 0 retransmits: share of its retransmissions that the L1 decodes and that a recovery decodes.  User 1 sends a new TB: the
share that fails given that the retransmission of user 0 fails, which a run takes as independent.  -> results/e2_partner.json"""
import glob
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "results"
out = {}
new = sorted(glob.glob(str(R / "e2_partner_new/m14_c*.npz")), key=lambda f: int(f.split("_c")[-1][:-4]))
a = [np.load(f) for f in new]; b = [np.load(R / "e2_uma_a" / Path(f).name) for f in new]
A = lambda k: np.concatenate([x[k] for x in a]); B = lambda k: np.concatenate([x[k] for x in b])
assert np.array_equal(A("gen_index"), B("gen_index")) and np.array_equal(A("point"), B("point"))
f0 = ~B("conv_t0")[:, 0]
out["slots"], out["first_failures_user0"], out["first_decisions_equal_pct"] = int(len(f0)), int(f0.sum()), 100 * float((A("conv_t0") == B("conv_t0")).mean())
alive = f0.copy()
for t in (1, 2, 3):
    la, lb = A(f"sep_c{t}")[alive, 0], B(f"sep_c{t}")[alive, 0]
    ra, rb = A(f"rec_it8_t{t}_h0")[alive, 0], B(f"rec_it8_t{t}_h0")[alive, 0]
    fa, fb = ~la, ~lb
    out[f"t{t}"] = {"tbs": int(alive.sum()), "l1_decodes_new_partner_pct": 100 * float(la.mean()), "l1_decodes_trace_pct": 100 * float(lb.mean()), "l1_equal_pct": 100 * float((la == lb).mean()),
                    "recovery_of_l1_failures_new_partner_pct": 100 * float(ra[fa].mean()), "recovery_of_l1_failures_trace_pct": 100 * float(rb[fb].mean())}
    u1 = ~A(f"fresh_l1_t{t}")[:, 1]                                   # the new TB of user 1 fails
    out[f"t{t}"].update({"new_tb_fails_pct": 100 * float(u1[alive].mean()), "new_tb_fails_given_retransmission_fails_pct": 100 * float(u1[alive][fa].mean()),
                         "new_tb_fails_given_retransmission_decodes_pct": 100 * float(u1[alive][la].mean())})
    alive &= ~B(f"sep_c{t}")[:, 0]
(R / "e2_partner.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

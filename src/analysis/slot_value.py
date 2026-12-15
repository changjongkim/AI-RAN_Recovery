#!/usr/bin/env python3
"""TBs that one recovery decodes, by what the L1 result says about its slot (Section 3.3, the order of Recovery Scheduler).

Every recovery of one slot takes the same time (the NRx detects both users), so the decoded TBs per recovery are the value
of the GPU time.  First transmissions of the slots of the table; with --set small the small cells.
usage: slot_value.py [--set macro] [--engine it8]        writes results/mot/slot_value_<set>.json"""
import argparse
import json
from pathlib import Path

import numpy as np

REC = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("--set", default="macro"); p.add_argument("--mcs", default="14"); p.add_argument("--engine", default="it8")
a = p.parse_args()
z = np.load(REC / "data/e1" / a.set / f"table_m{a.mcs}.npz")
blocks = int(z["cbfail_t0"].max())
fail = ~z["conv_t0"]
cb, ok = z["cbfail_t0"], z[f"rec_{a.engine}_t0_h0"]
n_fail = fail.sum(1)
every = ((cb >= blocks) & fail).sum(1)
decoded = (fail & ok).sum(1)
kinds = {"one_some": (n_fail == 1) & (every == 0), "one_every": (n_fail == 1) & (every == 1), "two_some": (n_fail == 2) & (every == 0),
         "two_mixed": (n_fail == 2) & (every == 1), "two_every": (n_fail == 2) & (every == 2), "one": n_fail == 1, "two": n_fail == 2}
any_ = n_fail > 0
out = {"slots": int(len(fail)), "slots_with_failure": int(any_.sum()), "mean_decoded": float(decoded[any_].mean()),
       "kinds": {k: {"share_pct": 100 * float(m.sum() / any_.sum()), "decoded_per_recovery": float(decoded[m].mean()), "slots": int(m.sum()),
                     "none_pct": 100 * float((decoded[m] == 0).mean())} for k, m in kinds.items()}}
# retransmissions: TBs that the L1 fails again, after a recovery that ran and failed (h1) or was rejected (h0)
alive_ran, alive_rej = fail & ~ok, fail
l1 = ~z["sep_c1"]
for name, al, h in (("again_ran", alive_ran & l1, 1), ("again_rejected", alive_rej & l1, 0)):
    out[name] = {"tbs": int(al.sum()), "decoded_pct": 100 * float(z[f"rec_{a.engine}_t1_h{h}"][al].mean())}
(REC / "results/mot").mkdir(exist_ok=True)
(REC / f"results/mot/slot_value_{a.set}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

#!/usr/bin/env python3
"""AI tokens lost per avoided retransmission of every way to spend the GPU time on the radio, with the same AI inference on the GPUs
(runs e7_ai and e7_ai_base, src/runtime/harq/ai_load.py).  Both differences are against Conventional with the same AI inference, number of
cells and seed.  Avoided retransmissions per second: the difference per new TB times the new TBs per second of the scheme (a user sends
one TB in each uplink slot, 400 per second, a retransmission or a new TB).  -> results/e1/ai_exchange.json"""
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "results/e1"
NAME = {"conventional|": "Conventional", "ai_for_ran|": "AI-for-RAN", "full|": "Reverb", "full|arrival": "Every Slot", "full|nopipelatest": "Simple Execution"}
rows = {}
for f in glob.glob(str(R / "macro_*ai60_s?.json")):
    m = re.match(r"macro_(\w+?)(_it\d)?_g4c(\d+)_(\w*)ai60_s(\d)\.json", os.path.basename(f))
    s = json.load(open(f))["summary"]
    rows.setdefault((int(m[3]), NAME[f"{m[1]}|{m[4]}"]), {})[m[5]] = (s["retx_per_100"], s["ai_tokens_per_s"], s["l1_late_pct"])
out = {}
for (c, n), v in sorted(rows.items()):
    b, cost = rows[(c, "Conventional")], []
    for k, (r, a, _) in v.items():
        if n != "Conventional":
            avoided = (b[k][0] - r) / 100 * 800 * c / (1 + r / 100)
            cost.append((b[k][1] - a) / avoided)
    x = np.mean(list(v.values()), axis=0)
    out.setdefault(str(c), {})[n] = {"runs": len(v), "retx_per_100": x[0], "retx_cut": float(np.mean([b[k][0] for k in v]) / x[0]), "ai_tokens_per_s": x[1],
                                     "ai_pct": 100 * x[1] / float(np.mean([b[k][1] for k in v])), "l1_late_pct": x[2], "tokens_per_avoided_retransmission": cost}
(R / "ai_exchange.json").write_text(json.dumps(out, indent=1))
for c, d in sorted(out.items(), key=lambda x: int(x[0])):
    for n, r in d.items():
        print(f"{c:>2s} cells {n:17s} runs {r['runs']} retx {r['retx_per_100']:5.2f} ({r['retx_cut']:.2f}x) AI {r['ai_tokens_per_s']:6.0f} tokens/s ({r['ai_pct']:3.0f}%) late L1 {r['l1_late_pct']:7.3f}%  tokens per avoided retransmission {[round(x) for x in r['tokens_per_avoided_retransmission']]}")

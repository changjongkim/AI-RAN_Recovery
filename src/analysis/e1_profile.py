#!/usr/bin/env python3
"""Iteration count of the large NRx for every server of the closed-loop runs (Section 4.2: the operator measures once which count
serves a number of cells best).  Uses the profiling seed (9) only; the reported runs use other seeds.
usage: e1_profile.py [SET]      reads results/e1/<set>_full_it?_g?c*_s9.json, writes results/e1/profile.json"""
import json
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results/e1"
name = sys.argv[1] if len(sys.argv) > 1 else "macro"
tag = "_" + sys.argv[2] if len(sys.argv) > 2 else ""    # e.g. a50b: the runs with partial load
rows = {}
for f in R.glob(f"{name}_full_it?_g?c*{tag}_s9.json"):
    m = re.match(name + r"_full_(it\d)_g(\d)c(\d+)" + tag + r"_s9\.json", f.name)
    if m:
        rows.setdefault((m.group(2), int(m.group(3))), {})[m.group(1)] = json.loads(f.read_text())["summary"]["retx_per_100"]
out = {}
for (g, c), v in sorted(rows.items()):
    best = min(v, key=v.get)
    out.setdefault(f"g{g}", {})[str(c)] = best
    print(f"{g} GPUs {c:2d} cells: " + "  ".join(f"{k} {x:.2f}" for k, x in sorted(v.items(), reverse=True)) + f"  -> {best}")
(R / ("profile.json" if name == "macro" and not tag else f"profile_{name}{tag}.json")).write_text(json.dumps(out, indent=1))

#!/usr/bin/env python3
"""Gate of the 8-RX long training (queue/todo, after n4b_eval_s30): prints "continue" when the receiver at s30
recovers more of the conventional failures than LMMSE + K-best on UMi, or gained at least 1 point over s25;
otherwise "stop" (the claim for 8 RX is then that the recovery path runs the neural receiver and K-best together).
usage: n4b_gate.py EVAL_S25.json EVAL_S30.json      (the decision goes to stdout, the numbers to stderr)
"""
import json
import sys

prev, cur = (json.load(open(p))["recovers_pct_of_conventional_failures"] for p in sys.argv[1:3])
nrx, kbest, gain = cur["nrx"], cur["baseline_lmmse_kbest"], cur["nrx"] - prev["nrx"]
print(f"s30: neural receiver {nrx:.1f}%, K-best {kbest:.1f}%, gain over s25 {gain:+.1f} pt", file=sys.stderr)
print("continue" if nrx > kbest or gain >= 1.0 else "stop")

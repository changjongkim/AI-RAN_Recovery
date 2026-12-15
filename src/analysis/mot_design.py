#!/usr/bin/env python3
"""Measurements of Section 3.2 that choose the rules of Recovery Gate (Section 4.2), from the decoded slots of the macro
cell (data/e1/macro, the slots of every server run) and of the small cell (n1_umi_v3_cb), with the timing of Section 5.1.
  groups     by failed code blocks of a TB at the first transmission: share of the failed TBs, share that the large NRx
             decodes, share of all recovered TBs
  grant      the same recoveries with the grant at the L1 result or after the recovery result: retransmissions per 100 TBs
  threshold  wait at the first transmission for TBs with at most K failed code blocks (K = 0-10): retransmissions, mean
             delivery time and share delivered within 10 ms; break_even: the share of successful recoveries from which a
             wait shortens the mean delivery time
  later      the rule at the retransmissions (macro cell): wait for every recovery, only with at most half of the code blocks
             failed, or never
Every decode of a retransmission is the recovery with the LLRs of the earlier recoveries in the buffer (they all ran).
writes results/mot/design.json        usage: RESULT_SUFFIX=_f35 N16_SUFFIX=d110_f35 python3 src/analysis/mot_design.py"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

REC = Path(__file__).resolve().parents[2]
os.chdir(REC)
sys.path[:0] = [str(REC / "src/analysis"), str(REC / "src/sim")]
from harq_latency import PATTERNS, SLOT, uplink_times          # noqa: E402
from paper_numbers import Timing                               # noqa: E402

TIMES = uplink_times(PATTERNS["DDDSU"], 300.0)
TOTAL = 4


def replay(d, first, later):
    """Delivery time (ms after the slot, inf: lost) and transmissions of every TB.  first: TBs whose grant waits for the
    recovery at the first transmission; later: list over the retransmissions of the same; None: no recovery at all.
    A TB that does not wait gets its grant at the L1 result, and its recovery runs at the same time."""
    n = len(d["l1"][0])
    done, tx, alive = np.full(n, np.inf), np.ones(n, int), np.ones(n, bool)
    arrive = np.zeros(n)                                      # arrival of the samples of transmission t
    for t in range(TOTAL):
        ok1 = alive & d["l1"][t]
        done[ok1] = np.minimum(done[ok1], arrive[ok1] + Timing.l1)
        alive &= ~d["l1"][t]
        wait = np.zeros(n, bool) if first is None else (first if t == 0 else later[t])
        rec = np.zeros(n, bool) if first is None else alive & d["rec"][t]
        result = arrive + Timing.l1 + Timing.run
        done[rec] = np.minimum(done[rec], result[rec])
        more = alive & ~(rec & wait)                          # a grant leaves for these
        if t + 1 < TOTAL:
            tx[more] += 1
            decide = np.where(wait, result, arrive + Timing.l1)
            slot = TIMES[np.searchsorted(TIMES, decide + Timing.lead - 1e-9)]
            arrive = np.where(more, slot + SLOT, arrive)
        alive = more & ~rec                                   # a granted TB that a recovery decodes needs no more decoding
    return done, tx


def potential(d, later):
    """Share (%) of the TBs the L1 fails, over every transmission, that a recovery decodes when each recovery ends in time and
    every failed TB waits: the closed-loop runs report the same share as recovered_pct."""
    n, alive, failed, good = len(d["l1"][0]), np.ones(len(d["l1"][0]), bool), 0, 0
    for t in range(TOTAL):
        alive = alive & ~d["l1"][t]
        ok = alive & d["rec"][t]
        failed, good = failed + int(alive.sum()), good + int(ok.sum())
        alive = alive & ~ok
    return 100 * good / failed


def stats(d, res, base):
    (t, n), (t0, _) = res, base
    f = ~d["l1"][0]
    both = f & np.isfinite(t) & np.isfinite(t0)
    return {"retx_per_100": 100 * float((n - 1).mean()), "lost_pct": 100 * float(np.isinf(t).mean()),
            "mean_ms": float(t[both].mean()), "mean_conventional_ms": float(t0[both].mean()), "p99_ms": float(np.percentile(t[both], 99)),
            "p99_conventional_ms": float(np.percentile(t0[both], 99)),
            **{f"within_{x}_pct": 100 * float((t[f] <= x).mean()) for x in (10, 20)}}


def macro():
    z = np.load("data/e1/macro/table_m14.npz")
    full = (1, 1, 3, 7)                                        # every earlier recovery ran
    return {"l1": [z["conv_t0"].ravel()] + [z[f"sep_c{t}"].ravel() for t in (1, 2, 3)],
            "rec": [z["rec_it8_t0_h0"].ravel()] + [z[f"rec_it8_t{t}_h{full[t]}"].ravel() for t in (1, 2, 3)],
            "cb": [z["cbfail_t0"].ravel()] + [z[f"cbfail_c{t}"].ravel() for t in (1, 2, 3)],
            "slot_fail": 100 * float((~z["conv_t0"].all(axis=1)).mean())}


def small():
    z = [np.load(f) for f in sorted(glob.glob("results/n1_umi_v3_cb_f35/c*.npz"))]
    c = lambda k: np.concatenate([x[k] for x in z])
    return {"l1": [c("conv_t0").ravel()] + [c(f"sep_c{t}").ravel() for t in (1, 2, 3)], "rec": [c(f"nrx_c{t}").ravel() for t in range(4)],
            "cb": [c("cbfail_t0").ravel()], "slot_fail": 100 * float((~c("conv_t0").all(axis=1)).mean())}


out = {"timing": {"l1": Timing.l1, "run": Timing.run, "lead": Timing.lead, "deadline": Timing.deadline}}
for cell, d in (("macro", macro()), ("small", small())):
    f, rec, cb = ~d["l1"][0], d["rec"][0], d["cb"][0]
    n = len(f)
    row = out[cell] = {"tbs": n, "failed": int(f.sum()), "slot_fail_pct": d["slot_fail"], "recovered_pct": 100 * float(rec[f].mean()),
                       "second_fail_pct": 100 * float((f & ~d["l1"][1]).mean())}      # TBs the L1 still fails after one retransmission
    row["groups"] = {f"{lo}-{hi}": {"share_pct": 100 * float(m.sum() / f.sum()), "decoded_pct": 100 * float(rec[m].mean()),
                                    "of_recovered_pct": 100 * float(rec[m].sum() / rec[f].sum()), "tbs": int(m.sum())}
                     for lo, hi in ((1, 3), (4, 6), (7, 9), (10, 10), (1, 5), (6, 9)) for m in [f & (cb >= lo) & (cb <= hi)]}
    row["by_count"] = {str(k): {"tbs": int((f & (cb == k)).sum()), "decoded_pct": 100 * float(rec[f & (cb == k)].mean())} for k in range(1, 11)}
    yes, no = np.ones(n, bool), np.zeros(n, bool)
    always, never = [None, yes, yes, yes], [None, no, no, no]
    conv = replay(d, None, None)
    row["grant"] = {"conventional": stats(d, conv, conv), "at_l1_result": stats(d, replay(d, no, never), conv),
                    "after_recovery": stats(d, replay(d, yes, always), conv)}
    row["potential_pct"] = potential(d, always)
    rng = np.random.default_rng(1)                             # control: the same number of TBs waits, chosen at random among the failed ones
    half = f & (cb <= 5)
    draws = []
    for _ in range(20):
        pick = np.zeros(n, bool)
        pick[rng.choice(np.flatnonzero(f), int(half.sum()), replace=False)] = True
        draws.append(stats(d, replay(d, pick, always), conv))
    row["random_wait"] = {k: float(np.mean([x[k] for x in draws])) for k in draws[0]}
    row["threshold"] = {str(k): stats(d, replay(d, cb <= k, always), conv) for k in range(0, 11)}
    # the effect of the first wait on the delivery time of a TB, by the result of the recovery; both cases use the same TBs
    w, g = replay(d, yes, always)[0], replay(d, no, always)[0]
    both = f & np.isfinite(w) & np.isfinite(g)
    gain, loss = float((g - w)[both & rec].mean()), float((w - g)[both & ~rec].mean())
    row["wait"] = {"later_if_not_decoded_ms": loss, "earlier_if_decoded_ms": gain}
    c = conv[0]
    both = f & np.isfinite(c) & np.isfinite(w)
    row["against_conventional"] = {"earlier_if_decoded_ms": float((c - w)[both & rec].mean()), "later_if_not_decoded_ms": float((w - c)[both & ~rec].mean())}
    if cell == "macro":
        z = np.load("data/e1/macro/table_m14.npz")
        row["real_time_nrx_pct"] = 100 * float(z["small_c0"].ravel()[f].mean())
        row["decoded_by_iterations_pct"] = {k: 100 * float(z[f"rec_it{k}_t0_h0"].ravel()[f].mean()) for k in ("8", "6", "5")}
        half = [None] + [d["cb"][t] <= 5 for t in (1, 2, 3)]
        row["later"] = {f"{a}_{b}": stats(d, replay(d, x, y), conv) for a, x in (("full", yes), ("select", cb <= 5))
                        for b, y in (("always", always), ("half", half), ("never", never))}
Path("results/mot").mkdir(exist_ok=True)
Path("results/mot/design.json").write_text(json.dumps(out, indent=1))
for cell in ("macro", "small"):
    r = out[cell]
    print(cell, {k: round(v, 2) for k, v in r.items() if isinstance(v, (int, float))})
    for k, g in r["groups"].items():
        print("   failed code blocks", k, {a: round(b, 1) for a, b in g.items()})
    print("   potential", round(r["potential_pct"], 1), "random wait", {k: round(v, 2) for k, v in r["random_wait"].items()})
    for part in ("grant", "threshold", "later"):
        for k, g in r.get(part, {}).items():
            print("  ", part, k, {a: round(b, 2) for a, b in g.items()})
    print("   wait", r["wait"], r["against_conventional"])

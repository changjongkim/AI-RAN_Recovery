#!/usr/bin/env python3
"""Macros of the closed-loop runs (E1) for the paper, from results/e1/summary_*.json (src/analysis/e1_summary.py).
Imported by paper_numbers.py: closed_loop() -> (values, checks).  Names: Rt<Metric><Scheme><Cells>, with the cells in words."""
import json
import os

import numpy as np

WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 6: "Six", 8: "Eight", 12: "Twelve", 16: "Sixteen", 20: "Twenty", 24: "TwentyFour"}
SCHEME = {"conventional": "Conv", "ai_for_ran": "Ai", "full": "Full", "select": "Select", "granted": "Granted"}


def rows_of(name):
    f = f"results/e1/summary_{name}.json"
    return json.load(open(f)) if os.path.exists(f) else {}


def schemes_of(rows, server, scheme):
    return rows.get(server, {}).get(scheme)


def closed_loop():
    v, checks = {}, {}
    rows = rows_of("macro")
    if not rows:
        return v, checks
    profile = json.load(open("results/e1/profile.json"))
    for key, schemes in rows.items():
        if "_" in key:                       # another grant lead, or a variant of the scheduler (below)
            continue
        g, c = key[1:].split("c")
        tail = ("OneGpu" if g == "1" else "") + WORD[int(c)]
        for s, r in schemes.items():
            if "_it" in s:                   # the iteration count of the profile; the other counts get the suffix It<n>
                n = {"5": "ItFive", "6": "ItSix", "8": "ItEight"}[s[-1]]
                v[f"RtRetx{SCHEME[s.split('_it')[0]]}{n}{tail}"] = (r["retx_per_100"]["mean"], 1)
                if s.split("_")[1] != profile[f"g{g}"][c]:
                    continue
            name = SCHEME[s.split("_it")[0]] + tail
            v[f"RtRetx{name}"] = (r["retx_per_100"]["mean"], 1)
            v[f"RtLost{name}"] = (r["lost_pct"]["mean"], 2)
            v[f"RtLate{name}"] = (r["l1_late_pct"]["mean"], 2)
            if "retx_cut" in r:
                v[f"RtCut{name}"] = (r["retx_cut"], 1)
                v[f"RtLostCut{name}"] = (r["lost_cut"], 1)
                v[f"RtMedian{name}"] = (r["median_delivery_ms"], 1)
                if "goodput_gain" in r:
                    v[f"RtThrFixed{name}"] = (r["goodput_gain"]["mean"], 2)          # throughput at the fixed MCS of the runs
                for t, w in (("10", "Ten"), ("15", "Fifteen"), ("20", "Twenty"), ("30", "Thirty"), ("50", "Fifty")):
                    v[f"RtBy{w}Ms{name}"] = (r["delivered_pct_of_failed"][t], 0)
            if "_it" in s:
                v[f"RtIterations{name}"] = (float(s.split("_it")[1]), 0)
                v[f"RtBusy{name}"] = (r["gpu_busy_pct"]["mean"], 0)
                v[f"RtRecovered{name}"] = (r["recovered_pct"]["mean"], 1)
                simple = rows.get(f"{key}_nopipelatest", {}).get("full_it8")          # the simple execution of Section 3.3
                if simple and s.startswith("full"):
                    v[f"RtOverSimple{tail}"] = (r["recovered_pct"]["mean"] / simple["recovered_pct"]["mean"], 1)
                    v[f"RtCutSimple{tail}"] = (simple.get("retx_cut", 0.0), 1)
        checks[f"e1_{key}_real_decodes_equal_the_table"] = all(r["agree"][0] == r["agree"][1] for r in schemes.values())
    if "RtRetxAiFour" in v and "RtRetxFullFour" in v:
        v["RtOverAiFour"] = (v["RtRetxAiFour"][0] / v["RtRetxFullFour"][0], 1)
    four = [k for k in rows if k.startswith("g4c") and "_" not in k]
    if four:
        late = [r["l1_late_pct"]["max"] for k in four for s, r in rows[k].items() if s.startswith("full_it") or s.startswith("select_it")]
        conv = [r["l1_late_pct"]["max"] for k in four for s, r in rows[k].items() if s == "conventional"]
        v["RtLateReverbMax"], v["RtLateConvMax"] = (max(late), 2), (max(conv), 2)
        diff = [r["l1_late_pct"]["mean"] - rows[k]["conventional"]["l1_late_pct"]["mean"] for k in four for s, r in rows[k].items() if s.startswith("full_it") and "conventional" in rows[k]
                and s.split("_")[1] == profile["g4"][k[3:]]]
        v["RtLateDiffMax"] = (max(diff), 2)
        checks["e1_late_l1_results_increase_by_less_than_0.1_points"] = bool(max(diff) < 0.1)       # abstract, introduction, conclusion
    if os.path.exists("results/e1/checks.json"):             # src/analysis/e1_checks.py
        c = json.load(open("results/e1/checks.json"))
        over = [100 * (x["interval_ms"] / x["inference_ms"] - 1) for x in c["interval"].values()]
        v["RtIntervalOverLow"], v["RtIntervalOverHigh"] = (min(over), 0), (max(over), 0)
        v["RtSpreadMax"] = (max(x["range_pct"] for x in c["spread"].values()), 1)
        for tag, cells in (("latest", (12, 16, 20, 24)), ("fifo", (12, 16, 20, 24)), ("local", (4, 8, 12, 16, 20, 24)), ("two", (8, 12, 16, 20, 24))):
            checks[f"e1_fewer_retransmissions_than_{tag}_in_every_run"] = all(x > 0 for n in cells for x in c["spread"][str(n)].get(tag, [1]))
    names = {"fifo": "Arrival", "nopipe": "NoOverlap", "latest": "Deadlines", "noreject": "NoReject", "arrival": "BeforeCrc", "two": "TwoPerGpu", "latereject": "LateReject", "local": "FixedGpu"}
    for key, schemes in rows.items():
        for tag, w in names.items():
            if key.endswith("_" + tag):
                c = int(key.split("_")[0].split("c")[1])
                for s, r in schemes.items():
                    if s.startswith("full_it"):
                        if s.split("_")[1] != profile[key[:2]][str(c)]:          # only the iterations that Reverb uses on this server
                            continue
                        v[f"RtCut{w}{WORD[c]}"], v[f"RtLate{w}{WORD[c]}"] = (r.get("retx_cut", 0.0), 2), (r["l1_late_pct"]["mean"], 2)
                        v[f"RtRetx{w}{WORD[c]}"] = (r["retx_per_100"]["mean"], 1)
                        v[f"RtByTenMs{w}{WORD[c]}"] = (r["delivered_pct_of_failed"]["10"], 0)
                        base = schemes_of(rows, key.split("_")[0], s)
                        if base:                     # retransmissions of Reverb below the variant, on the seeds of both
                            v[f"RtFewer{w}{WORD[c]}"] = (100 * (1 - base["retx_per_100"]["mean"] / r["retx_per_100"]["mean"]), 0)
    late = [x for k, (x, _) in v.items() if k.startswith("RtFewerLateReject")]
    if late:
        v["RtFewerLateRejectMax"] = (max(late), 0)
    fifo = [x for k, (x, _) in v.items() if k.startswith("RtFewerArrival") and any(k.endswith(WORD[c]) for c in (12, 16, 20, 24))]
    if fifo:
        v["RtFewerArrivalLow"], v["RtFewerArrivalHigh"] = (min(fifo), 0), (max(fifo), 0)
    gains = {}                               # link adaptation: throughput against Conventional, by cells, over the SNR points
    for key, schemes in rows_of("la").items():
        c = key.split("_")[0][1:].split("c")
        for s, r in schemes.items():
            if "_it" in s and s.split("_")[1] != profile[f"g{c[0]}"][c[1]]:
                continue
            if "goodput_gain" in r and not s.startswith("conv"):
                gains.setdefault((SCHEME[s.split("_it")[0]], int(c[1])), []).append((r["goodput_gain"]["mean"], r["mean_mcs_index"]["mean"]))
    for (w, c), g in gains.items():
        x = [a for a, _ in g]
        v[f"RtThr{w}{WORD[c]}"], v[f"RtThrLow{w}{WORD[c]}"], v[f"RtThrHigh{w}{WORD[c]}"] = (sum(x) / len(x), 2), (min(x), 2), (max(x), 2)
    mix = {o: {c: rows.get(f"g4c{c}_mixit5{o}", {}).get("full_it8", {}).get("retx_per_100", {}).get("mean") for c in (8, 16, 24)}        # cells of eight and of five iterations
           for o in ("", "rate", "latest", "deadline", "arrival")}
    done = [o for o in ("latest", "deadline", "arrival") if all(mix[o].values())]          # the text names the orders that are complete
    if done and all(x for o in ("", "rate") for x in mix[o].values()):
        less = [100 * (1 - mix[""][c] / mix[o][c]) for o in done for c in (8, 16, 24)]
        v["RtMixedFewerLow"], v["RtMixedFewerHigh"] = (min(less), 0), (max(less), 0)
        v["RtMixedRateDiff"] = (max(abs(100 * (1 - mix[""][c] / mix["rate"][c])) for c in (8, 16, 24)), 1)
        v["RtMixedTimeRatio"] = (4.6 / 3.05, 1)                                                                  # INFERENCE of src/runtime/harq/runs.py
        checks["e1_mixed_order_better_than_by_time"] = bool(min(less) > 0)
    fixed = {}                               # two users: the iterations of Receiver Selector against eight for every server (Section 5.6)
    for c in (4, 8, 12, 16, 20, 24):
        r = rows.get(f"g4c{c}", {})
        best = r.get(f"full_{profile['g4'][str(c)]}")
        if best and "full_it8" in r:
            fixed[c] = r["full_it8"]["retx_per_100"]["mean"] / best["retx_per_100"]["mean"]
    if len(fixed) == 6:
        v["RtIterGainMax"] = (max(fixed.values()), 2)
        checks["e1_selected_iterations_no_worse_than_eight"] = all(x > 0.99 for x in fixed.values())
    four = rows_of("u4m14")                     # cells with four users (exp/e4_closed.sh)
    if four and os.path.exists("results/e1/profile_u4m14.json"):
        chosen = json.load(open("results/e1/profile_u4m14.json"))["g4"]
        for c, it in chosen.items():
            r, w = four.get(f"g4c{c}", {}), WORD[int(c)]
            if "conventional" in r and f"full_{it}" in r:
                best = r[f"full_{it}"]
                v[f"RtFourRetxConv{w}"], v[f"RtFourRetxFull{w}"] = (r["conventional"]["retx_per_100"]["mean"], 1), (best["retx_per_100"]["mean"], 1)
                v[f"RtFourCut{w}"], v[f"RtFourIterations{w}"] = (best["retx_cut"], 2), (float(it[2:]), 0)
                v[f"RtFourLate{w}"], v["RtFourFail"] = (best["l1_late_pct"]["mean"], 2), (r["conventional"]["first_fail_pct"]["mean"], 1)
                checks[f"e4_four_users_{c}_cells_fewer_retransmissions"] = bool(best["retx_cut"] > 1.0)
    if os.path.exists("results/e1/harq_state.json"):        # Section 4.1: HARQ processes in use, recoveries after the deadline
        h = json.load(open("results/e1/harq_state.json"))
        v["RtHarqProcesses"], v["RtHarqProcessesConv"] = (max(h[k]["processes_max"] for k in ("full", "select") if k in h), 0), (h["conventional"]["processes_max"], 0)
        v["RtTimerRunsMax"] = (max(h[k]["late_pct_of_runs_max"] for k in ("full", "select") if k in h), 1)
        checks["e1_harq_processes_within_the_16_of_the_device"] = bool(v["RtHarqProcesses"][0] <= 16)
    if os.path.exists("results/e1/combine_cost.json"):       # the parts of a recovery that a run does not execute, memory (Sections 4.5 and 5.4)
        k = json.load(open("results/e1/combine_cost.json"))
        v["RtSumMs"] = (max(x["p99"] for x in k["us"].values()) / 1000, 2)
        v["RtRingMb"] = (5 * k["slot_bytes"] * 24 / 1e6, 0)                 # uplink slots that arrive within D = 11.0 ms (one every 2.5 ms), 24 cells
        v["RtMemoryGb"] = (np.ceil(10 * (5 * k["slot_bytes"] * 24 + 24 * 2 * v["RtHarqProcesses"][0] * 4 * k["entry_bytes_per_tb"]) / 1e9) / 10, 1)
        v["RtBuffersMb"] = (24 * 2 * v["RtHarqProcesses"][0] * 4 * k["entry_bytes_per_tb"] / 1e6, 0)      # every process in use with four entries
    if os.path.exists("results/e1/value_macro.json"):
        ev = json.load(open("results/e1/value_macro.json"))["evaluation_rows"][1]
        v["RtProfileSlots"] = (len(np.load("data/e1/macro/table_m14.npz")["point"]) - ev, 0)
        v["RtEvaluationTbs"] = (2 * ev, 0)
    return v, checks


if __name__ == "__main__":
    vals, ch = closed_loop()
    for k, (x, d) in vals.items():
        print(f"{k} {x:.{d}f}")
    print({k: ok for k, ok in ch.items() if not ok} or "checks passed")

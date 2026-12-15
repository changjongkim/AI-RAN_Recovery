#!/usr/bin/env python3
"""Macros of Section 3 after the restructuring of 2026-12-14 (panels: figures/paper/make_mot_figures.py), imported by
paper_numbers.py: motivation_review(Timing) -> (values, checks).  A source that does not exist yet adds no macro."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
from harq_latency import PATTERNS, uplink_times          # noqa: E402


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def server_data():
    """Data of Figure 5(a), (b), (d) and Figure 6(d): the closed-loop runs once all of them exist (tags nopipelatest, twofixedlatest,
    fourfixedlatest), else the slot runtime of Section 5 (first transmissions only: n16, n38).  {"source", "share": slots with a
    failed TB (%), "path": ms, "recovered": {gpus: {cells: %}}, "late": {recoveries at once: {cells: %}}, "iterations": {it: {cells: %}}}"""
    rows = load("results/e1/summary_macro.json") or {}
    pick = lambda tag, g, it, key: {int(k.split("_")[0].split("c")[1]): r[f"full_it{it}"][key]["mean"] for k, r in rows.items()
                                    if k.startswith(f"g{g}c") and k.endswith("_" + tag) and f"full_it{it}" in r}
    late = {n: pick(t, 4, 8, "l1_late_pct") for n, t in (("1", "nopipelatest"), ("2", "twofixedlatest"), ("4", "fourfixedlatest"))}
    recovered = {g: pick("nopipelatest", g, 8, "recovered_pct") for g in (1, 4)}
    its = {i: pick("nopipelatest", 4, int(i), "recovered_pct") for i in ("8", "6", "5")}
    if all(len(x) == 6 for x in (*late.values(), *recovered.values(), *its.values())):
        one = rows["g1c1_nopipelatest"]["full_it8"]
        conv = {int(k[3:]): r["conventional"]["l1_late_pct"]["mean"] for k, r in rows.items() if k.startswith("g4c") and "_" not in k and "conventional" in r}
        not_run = {i: pick("nopipelatest", 4, int(i), "not_run_pct") for i in ("8", "5")}
        crowd = {n: pick(t, 4, 8, "recovered_pct") for n, t in (("2", "twofixedlatest"), ("4", "fourfixedlatest"))}
        return {"crowd": crowd, "l1_only": conv, "potential": load("results/mot/design.json")["macro"]["potential_pct"], "not_run": not_run,
                "spread": pick("nopipespreadlatest", 4, 8, "recovered_pct"), "source": "closed loop", "share": one["slots_with_failure_pct"]["mean"], "path": one["recovery_ms"][0],
                "recovered": recovered, "late": late, "iterations": its}
    import paper_numbers as pn
    rec, slow = pn.runtime_rows()
    tag = lambda g, x="": f"allb68{'g4' if g == 4 else ''}{pn.N16}{x}"
    n38 = load("results/n38/summary.json")
    return {"crowd": None, "l1_only": dict(slow[f"offb68g4{pn.N16}"]), "potential": load("results/mot/design.json")["macro"]["recovered_pct"], "not_run": None, "spread": {}, "source": "slot runtime", "share": load("results/mot/design.json")["macro"]["slot_fail_pct"], "path": pn.PATH["p50_ms"],
            "recovered": {g: dict(rec[tag(g)]) for g in (1, 4)}, "late": {n: dict(slow[tag(4, x)]) for n, x in (("1", ""), ("2", "l2"), ("4", "l4"))},
            "iterations": {i: {int(c): r["recovered_pct"] for c, r in n38[i]["load"].items()} for i in ("8", "6", "5")}}


def users_decoded(users):
    """Share (%) of the first transmissions the L1 fails that the NRx decodes, by iterations, for three users (MCS 10, Eb/No
    6-12 dB, exp/e4_users.sh) and four users (MCS 10, 10-16 dB, exp/e4_closed.sh STEP=rescue); the share the L1 fails."""
    files = [f"results/e4/closed_u4_c{k}.json" for k in (0, 1)] if users == 4 else ["results/e4/rescue_u3_m10.json"]
    d = [load(f) for f in files]
    if not all(d) or not os.path.exists("results/e4/closed_u4_c1.json"):      # before the four-user traces: both at MCS 14 and 6-12 dB (N36, as Section 5.6)
        n36 = load("results/n36/summary.json")
        fail = {3: 768, 4: 1024}[users]
        return ({i: n36[f"u{users}_it{i}"]["rescued_pct"] for i in range(4, 9)}, 100 * n36[f"u{users}_it8"]["conv_failed"] / fail)
    w = [x["conv_failed"] for x in d]
    by = {}
    for x, n in zip(d, w):
        for e in x["engines"].values():
            by[e["iterations"]] = by.get(e["iterations"], 0.0) + e["rescued_pct_of_failed"] * n / sum(w)
    return by, 100 * sum(w) / sum(x["tbs"] for x in d)


def motivation_review(Timing, l1_deadline):
    v, checks = {}, {}
    # 3.1 receivers on the TBs the cuPHY L1 fails (exp/e3_classical.sh), run times
    d = load("results/e3_e2_uma_a.json")
    if d:
        dec = d["decoded_pct_of_l1_failures"]
        v["MotLOneFailed"], v["MotLOneSlots"] = (d["failed_tbs"], 0), (256 * d["chunks"], 0)
        for name, key in (("Idd", "lslin_idd3"), ("Kbest", "baseline_lmmse_kbest"), ("Bound", "baseline_perf_csi_kbest"), ("Lmmse", "baseline_lslin_lmmse")):
            v[f"MotLOne{name}"] = (dec[key], 0)
        run = d["runtime_receivers_pct"]           # the receivers of the runtime on the same TBs
        for name, key in (("Iterations", "sep50_c0"), ("SmallNrx", "small_c0"), ("LargeNrx", "rec_it8_t0_h0")):
            v[f"MotLOne{name}"] = (run[key], 0)
        checks["mot_large_nrx_decodes_the_most_of_the_l1_failures"] = bool(run["rec_it8_t0_h0"] > max(run["small_c0"], run["sep50_c0"], dec["lslin_idd3"], dec["baseline_lmmse_kbest"]))
        checks["mot_tf_and_tensorrt_nrx_agree"] = bool(d["nrx_tf_vs_tensorrt_disagree_pct"] < 2.0)
    k = load("results/kbest_gpu_time.json")["r4_u2"]
    v["MotKbestOverNrx"] = (k["kbest_det"]["median_ms"] / k["nrx"]["median_ms"], 0)
    v["MotNrxPublishedMs"] = (k["nrx"]["median_ms"], 1)
    lanes = {r["lanes"]: r for r in load("results/n13_lanes.json")["large"]}
    v["MotTimeLargeTwo"], v["MotRunsOne"], v["MotRunsFour"] = (lanes[2]["latency_ms_mean"], 1), (lanes[1]["runs_per_s"], 0), (lanes[4]["runs_per_s"], 0)
    checks["mot_large_inference_exceeds_the_l1_deadline"] = bool(lanes[1]["latency_ms_mean"] > l1_deadline)
    checks["mot_two_runs_use_the_time_to_the_deadline"] = bool(lanes[2]["latency_ms_mean"] >= Timing.deadline - Timing.l1)
    checks["mot_kbest_ends_after_the_recovery_deadline"] = bool(k["kbest_det"]["median_ms"] > Timing.deadline)
    # 3.2 grant time, failed code blocks, waiting rules (src/analysis/mot_design.py)
    d = load("results/mot/design.json")
    m, s = d["macro"], d["small"]
    v["MotSlotsWithoutFailure"] = (100 - m["slot_fail_pct"], 0)
    for tag, r in (("Macro", m), ("Small", s)):
        for name, g in (("Half", "1-5"), ("More", "6-9"), ("All", "10-10")):
            v[f"MotCb{name}{tag}"] = (r["groups"][g]["decoded_pct"], 0)
            v[f"MotCb{name}Share{tag}"] = (r["groups"][g]["share_pct"], 0)
    v["MotCbAllOfRecovered"] = (m["groups"]["10-10"]["of_recovered_pct"], 0)
    t = m["threshold"]
    v["MotWaitHalfRetx"], v["MotWaitThreeRetx"], v["MotWaitNineRetx"] = (t["5"]["retx_per_100"], 1), (t["3"]["retx_per_100"], 1), (t["9"]["retx_per_100"], 1)
    v["MotWaitHalfMs"], v["MotWaitAllMs"], v["MotWaitNoneMs"] = (t["5"]["mean_ms"], 1), (t["10"]["mean_ms"], 1), (t["5"]["mean_conventional_ms"], 1)
    ts = d["small"]["threshold"]
    v["EvalWaitSmallAddedMs"], v["EvalWaitSmallSaved"] = (ts["10"]["mean_ms"] - ts["5"]["mean_ms"], 1), (ts["5"]["retx_per_100"] - ts["10"]["retx_per_100"], 1)
    g = {k: m["grant"][k]["retx_per_100"] for k in m["grant"]}
    v["MotGrantLossPct"] = (100 * (g["at_l1_result"] - g["after_recovery"]) / (g["conventional"] - g["after_recovery"]), 0)
    checks["mot_selective_wait_better_than_conventional_in_both_cells"] = all(
        d[c]["threshold"]["5"]["mean_ms"] < d[c]["threshold"]["5"]["mean_conventional_ms"] and
        d[c]["threshold"]["5"]["retx_per_100"] < d[c]["grant"]["conventional"]["retx_per_100"] for c in ("macro", "small"))
    for tag, r in (("Macro", m), ("Small", s)):           # the code blocks against a random choice of the same number of waiting TBs
        saved = lambda x: r["threshold"]["0"]["retx_per_100"] - x["retx_per_100"]
        v[f"EvalRandomWaitCut{tag}"] = (saved(r["threshold"]["5"]) / saved(r["random_wait"]), 1)
        checks[f"mot_code_blocks_better_than_random_{tag}"] = bool(saved(r["threshold"]["5"]) > saved(r["random_wait"])
                                                                  and r["threshold"]["5"]["mean_ms"] < r["random_wait"]["mean_ms"])
    it = m["decoded_by_iterations_pct"]
    v["MotIterGainFiveSix"], v["MotIterGainSixEight"] = (it["6"] - it["5"], 1), (it["8"] - it["6"], 1)
    l = m["later"]
    v["MotLaterWaitSaved"] = (l["full_never"]["retx_per_100"] - l["full_always"]["retx_per_100"], 1)
    v["MotLaterWaitSavedSelect"] = (l["select_never"]["retx_per_100"] - l["select_always"]["retx_per_100"], 1)
    v["MotLaterWaitMeanMs"] = (l["full_always"]["mean_ms"] - l["full_never"]["mean_ms"], 1)
    v["MotEarlierMs"] = (Timing.l1 + Timing.run, 1)
    ul = uplink_times(PATTERNS["DDDSU"], 100.0)
    first, last = ul[np.searchsorted(ul, Timing.l1 + Timing.lead)], ul[np.searchsorted(ul, Timing.deadline + Timing.lead - 1e-9)]
    v["MotWaitMaxMs"] = (float(last - first), 1)                  # U_r - U_s of Section 4.1
    v["MotSecondFail"] = (m["second_fail_pct"], 0)
    v["MotLOneSmallNrxAll"] = (m["real_time_nrx_pct"], 0)          # the two NRx on every TB that the cuPHY L1 fails (N3 slots)
    # 3.3 and 3.4: simple execution on the server (server_data)
    d = server_data()
    cell = d["share"] / 100 * d["path"] / 2.5
    v["MotDemandSlots"], v["MotDemandPathMs"], v["MotDemandCell"] = (d["share"], 1), (d["path"], 1), (cell, 2)
    v["MotDemandOneGpuCells"], v["MotDemandFourGpuCells"] = (int(np.floor(1 / cell)) + 1, 0), (int(np.floor(4 / cell)) + 1, 0)
    for name, g, c in (("OneOne", 1, 1), ("OneEight", 1, 8), ("FourFour", 4, 4), ("FourEight", 4, 8), ("FourMax", 4, 24)):
        v[f"MotRecovered{name}"] = (d["recovered"][g][c], 0)
    v["MotRecoveredFourMax"] = (d["recovered"][4][24], 1)          # one decimal: the missed share below follows from the printed values
    lanes = {r["lanes"]: r for r in load("results/n13_lanes.json")["large"]}
    v["MotDemandInferenceCell"] = (d["share"] / 100 * lanes[1]["latency_ms_mean"] / 2.5, 2)      # only the inference occupies the GPU
    k = load("results/mot/slot_value_macro.json")["kinds"]         # src/analysis/slot_value.py
    v["MotValueAll"], v["MotValueSome"], v["MotValueTwo"] = [(k[x]["decoded_per_recovery"], 2) for x in ("one_every", "one_some", "two")]
    v["MotValueRatio"], v["MotValueAllShare"] = (k["two"]["decoded_per_recovery"] / k["one_every"]["decoded_per_recovery"], 1), (k["one_every"]["share_pct"], 0)
    checks["mot_lowest_value_is_the_most_frequent"] = bool(k["one_every"]["share_pct"] > 50)
    v["MotLateNone"] = (d["l1_only"][24], 2)
    if d["crowd"]:
        v["MotCrowdEight"] = (d["crowd"]["2"][8], 0)
        checks["mot_concurrent_recoveries_recover_fewer"] = all(d["crowd"]["2"][c] < d["recovered"][4][c] for c in d["crowd"]["2"])
        checks["mot_concurrent_recoveries_delay_the_l1"] = bool(d["late"]["2"][24] > 10 * d["late"]["1"][24])
    if d["potential"]:
        v["MotPotential"] = (d["potential"], 0)
        v["MotMissedMax"] = (100 * (1 - d["recovered"][4][24] / d["potential"]), 0)      # share of the recoverable TBs lost to the GPUs
    if d["not_run"]:
        v["MotNotRunMax"], v["MotNotRunFour"] = (d["not_run"]["8"][24], 0), (d["not_run"]["8"][4], 0)
        v["MotRunFive"], v["MotRunEight"] = (100 - d["not_run"]["5"][24], 0), (100 - d["not_run"]["8"][24], 0)
        checks["mot_light_server_recovers_the_potential"] = bool(d["recovered"][4][4] > 0.93 * d["potential"])
        if len(d["spread"]) == 6:
            diff = {c: abs(d["spread"][c] - d["recovered"][4][c]) for c in d["spread"]}      # points; the control refuted a loss from simultaneous slots
            v["MotSpreadDiffMax"] = (max(diff.values()), 1)
            checks["mot_spread_slots_do_not_change_the_recovered_share"] = bool(max(diff.values()) < 1.5)
    v["MotLateOne"], v["MotLateTwo"], v["MotLateFour"] = (d["late"]["1"][24], 2), (d["late"]["2"][24], 1), (d["late"]["4"][24], 1)
    r = lambda c, it: d["iterations"][str(it)][c]
    cells = sorted(d["iterations"]["8"])
    v["MotIterFewEight"], v["MotIterFewFive"] = (r(4, 8), 0), (r(4, 5), 0)
    gain = {c: r(c, 5) / r(c, 8) for c in cells}
    first = min(c for c in cells if all(gain[x] > 1 for x in cells if x >= c))
    path = {i: load("results/n38/summary.json")[i]["path_median_ms"] for i in ("8", "5")}
    share = load("results/mot/design.json")["macro"]["decoded_by_iterations_pct"]
    v["MotIterShareEight"], v["MotIterShareFive"] = (share["8"], 0), (share["5"], 0)
    v["MotIterRateGain"] = (share["5"] / path["5"] / (share["8"] / path["8"]), 2)
    v["MotIterFiveFrom"], v["MotIterFiveGainMax"] = (first, 0), (max(gain[c] for c in cells if c >= first), 2)
    v["MotIterMaxEight"], v["MotIterMaxFive"] = (r(24, 8), 0), (r(24, 5), 0)
    checks["mot_eight_iterations_recover_the_most_with_four_cells"] = bool(r(4, 8) > r(4, 5))
    n36 = load("results/n36/summary.json")
    avail = Timing.deadline - Timing.l1
    v["MotIterAvailMs"] = (avail, 1)
    v["MotIterFourFit"] = (max(i for i in range(4, 9) if n36[f"u4_it{i}"]["path_p99_ms"] <= avail), 0)
    v["MotIterPathFourEight"], v["MotIterPathTwoEight"] = (np.ceil(n36["u4_it8"]["path_p99_ms"] * 10 - 1e-9) / 10, 1), (Timing.run, 1)
    for u, w in ((3, "Three"), (4, "Four")):
        by, fail = users_decoded(u)
        if by:
            v[f"MotFail{w}Users"] = (fail, 1)
            if u == 4:
                fit = v["MotIterFourFit"][0]
                v["MotIterFourEight"], v["MotIterFourBest"], v["MotIterFourFive"] = (by[8], 0), (by[fit], 0), (by[5], 0)
                checks["mot_four_users_more_iterations_decode_more"] = bool(by[8] > by[fit] > by[4])
    return v, checks


if __name__ == "__main__":
    from paper_numbers import Timing, L1_DEADLINE_MS
    a, c = motivation_review(Timing, L1_DEADLINE_MS)
    for k, (x, n) in a.items():
        print(f"{k} {x:.{n}f}")
    print({k: ok for k, ok in c.items() if not ok} or "checks passed")

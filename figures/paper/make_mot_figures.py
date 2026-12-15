#!/usr/bin/env python3
"""Panels of Section 3 (Motivational Analysis), restructured on 2026-12-14: every figure belongs to one decision of the design.
  receivers()  Figure 3  can a failed TB be decoded again, and at what cost (recovery receiver, only slots with a failed TB)
  grant()      Figure 4  why the grant has to wait, and for which TBs (Recovery Gate)
  server()     Figure 5  recovered TBs, value of one recovery and contention on shared GPUs (Recovery Scheduler)
Twelve panels since the review of 2026-12-14, 04:25 (docs/review_2026-12-14_round29.md): the cost per uplink slot and the demand line are
in the text, frequency and recovery by failed code blocks share one panel, run time and decoded TBs by iterations share one panel.
  selection()  Figure 6  the best receiver and iteration count change with the cell and the load (Receiver Selector)
Data: results/e3_e2_uma_a.json (exp/e3_classical.sh, the TBs that the cuPHY L1 fails), results/mot/design.json
(src/analysis/mot_design.py), results/e1/summary_macro.json (closed-loop runs; tag nopipelatest = recoveries in the order of
arrival, one at a time per GPU, none after its latest start), results/n13_lanes.json, results/n36, n38, e4 (users).
Run with RESULT_SUFFIX=_f35 N16_SUFFIX=d110_f35.  A panel whose data is missing is skipped with a message."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_paper_figures import (plt, style, save, merged, runs, inner_legend, ylabel, bars, Timing, CELL, CONV, RX, GPUS, BOUND, INK,  # noqa: E402
                                VALUE, ROW4, RES, TRUE, L1_MEDIAN_MS, Y_DECODED, Y_DELIVERED, Y_RECOVERED, Y_REDUCTION, Y_LATE)

NRX, WAIT = RX["Large NRx"], "#c4561d"
NRX_LIGHT = "#f6c9a6"
GRANT_AT_L1 = "#d9b38c"
USERS = {"2 Users": "#b9d9cf", "3 Users": "#6fb3a0", "4 Users": "#2e7d6b"}
ITERS = {"8": "#6b4f2a", "6": "#a87f4b", "5": "#dbb98a"}
CONCURRENT = {"1": "#e07b39", "2": "#b23a6f", "4": "#5b2a6b"}
DASH = (0, (4, 3))
ROW3 = 2.3                           # height of Figure 3 (seven receivers)
SIZE = 11.5                          # axis labels and ticks of the narrow panels


def load(*path):
    f = os.path.join(RES, *path)
    return json.load(open(f)) if os.path.exists(f) else None


def narrow(ax):
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(12.5)


def receivers():
    d = load("e3_e2_uma_a.json")
    if d is None:                         # before E3: the failed TBs of the LMMSE receiver of the published code (n5 runs)
        print("Figure 3(a): failed TBs of the LMMSE receiver")
        reps = [load(f"{n}.json") for n in runs("n5_uma_v3", "n5_uma_more1", "n5_uma_more2", "n5_uma_more3")]
        w = np.array([r["fail_pct"]["baseline_lslin_lmmse"] * r["slots"] for r in reps])
        v = {k: float(np.dot(w, [r["recovers_pct_of_conventional_failures"][k] for r in reps]) / w.sum())
             for k in ("baseline_lslin_lmmse@50", "lslin_idd3", "baseline_lmmse_kbest", "nrx_rt", "nrx", "baseline_perf_csi_kbest")}
    else:
        v = {**d["decoded_pct_of_l1_failures"]}
        v.update({"baseline_lslin_lmmse@50": d["runtime_receivers_pct"]["sep50_c0"], "nrx_rt": d["runtime_receivers_pct"]["small_c0"],
                  "nrx": d["runtime_receivers_pct"]["rec_it8_t0_h0"]})          # the receivers of the runtime
    if v:
        keys = {"More LDPC Iterations": "baseline_lslin_lmmse@50", "LMMSE of the Published Code": "baseline_lslin_lmmse",
                "Iterative Detection and Decoding": "lslin_idd3", "K-Best Detection": "baseline_lmmse_kbest", "Real-Time NRx": "nrx_rt", "Large NRx": "nrx", TRUE: "baseline_perf_csi_kbest"}
        fig, ax = plt.subplots(figsize=(5.5, ROW3))
        y = np.arange(len(keys))[::-1]
        bs = ax.barh(y, [v[k] for k in keys.values()], height=0.62, color=[{"LMMSE of the Published Code": "#cfccc1"}.get(k, RX.get(k, "white")) for k in keys], zorder=3)
        bs[-1].set_hatch("////"); bs[-1].set_edgecolor(BOUND); bs[-1].set_linewidth(0.8)
        for b in bs:
            ax.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2, f"{b.get_width():.0f}", ha="left", va="center", fontsize=VALUE)
        ax.set_yticks(y); ax.set_yticklabels(list(keys), fontsize=10.5)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.tick_params(axis="x", labelsize=12)
        ax.set_xlabel("Failed TBs Decoded (%)", fontsize=12)
        style(ax, grid="x")
        save(fig, "mot_receivers")

    lanes = load("n13_lanes.json")
    one = {k: next(r for r in lanes[k] if r["lanes"] == 1)["latency_ms_mean"] for k in ("small", "large")}
    # (b) one slot: the L1 pipeline, the inference of the two NRx, the recovery path, against the time each of them has: the L1
    # deadline from the arrival of the samples, and the time from the L1 result to the recovery deadline
    rows = [("L1", L1_MEDIAN_MS, CONV), ("Real-Time\nNRx", one["small"], RX["Real-Time NRx"]), ("Large\nNRx", one["large"], NRX), ("Recovery\nPath", Timing.path, WAIT)]
    fig, ax = plt.subplots(figsize=(4.6, ROW3))
    bs = ax.bar(range(4), [r[1] for r in rows], width=0.6, color=[r[2] for r in rows], zorder=3)
    for b in bs:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=VALUE - 1,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=4)
    for at, label in ((4.0, "L1 Deadline"), (Timing.deadline - Timing.l1, "Recovery Budget")):
        ax.axhline(at, color=INK, linewidth=1.3, linestyle=DASH, zorder=2)
        ax.text(-0.45, at + 0.25, label, ha="left", va="bottom", fontsize=10.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([r[0] for r in rows], fontsize=10.5, linespacing=0.95)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0, 12); ax.set_yticks([0, 4, 8, 12]); ax.tick_params(axis="y", labelsize=12)
    ax.set_ylabel("Time (ms)", fontsize=12.5); style(ax)
    save(fig, "mot_runtime")


def grant():
    d = load("mot", "design.json")
    import paper_numbers as pn
    lat = pn.latency_policies()
    # (a) the same recoveries with two grant times
    rows = [("Conventional", lat["harq_only"], CONV), ("Recovery, Grant\nat L1 Result", lat["parallel"], GRANT_AT_L1),
            ("Recovery, Grant\nafter Recovery", lat["wait"], WAIT)]
    fig, ax = plt.subplots(figsize=(3.6, ROW4))
    y = np.arange(3)[::-1]
    bs = ax.barh(y, [r[1]["retx_per_100"] for r in rows], height=0.6, color=[r[2] for r in rows], zorder=3)
    for b in bs:
        ax.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}", ha="left", va="center", fontsize=VALUE)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=10.5, linespacing=0.95)
    ax.set_xlim(0, 27); ax.set_xticks([0, 10, 20]); ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel("Retransmissions per 100 TBs", fontsize=12); ax.xaxis.set_label_coords(0.3, -0.2)
    style(ax, grid="x")
    save(fig, "mot_grant")
    # (b) delivery time of the failed TBs with the grant at the L1 result and after every recovery
    from harq_latency import simulate
    conv, rec, steps, conv_steps, cand = pn.load_traces(pn.MACRO_SETS)
    fig, ax = plt.subplots(figsize=(3.2, ROW4))
    for pol, st, color in (("harq_only", conv_steps, CONV), ("wait", steps, WAIT)):
        done, _ = simulate(conv, rec, st, cand, pol, "DDDSU", pn.Timing, l1_steps=conv_steps)
        t = np.sort(done[~conv]); fin = np.isfinite(t)
        x = np.concatenate([[0], np.repeat(t[fin], 2), [55]])
        ax.plot(x, np.concatenate([[0, 0], np.repeat(np.arange(1, fin.sum() + 1) / t.size * 100, 2)])[:x.size], color=color, linewidth=2.3)
    ax.set_xlim(0, 50); ax.set_xticks([0, 20, 40]); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Delivery Time (ms)"); ylabel(ax, Y_DELIVERED, SIZE); narrow(ax); style(ax, grid="both")
    inner_legend(ax, [("Conventional", CONV), ("Wait", WAIT)], loc="lower right", ncol=1, size=10.5)
    save(fig, "mot_delay")
    # (c) the failed TBs by failed code blocks: the height is the share of the failed TBs, the filled part is what the large NRx decodes
    groups = {"1-5": "1-5", "6-9": "6-9", "10-10": "10"}
    fig, ax = plt.subplots(figsize=(3.6, ROW4))
    for k, (cell, key) in enumerate((("Macro Cell", "macro"), ("Small Cell", "small"))):
        g = [d[key]["groups"][x] for x in groups]
        x = np.arange(3) + (k - 0.5) * 0.4
        ax.bar(x, [r["share_pct"] for r in g], width=0.36, facecolor="white", edgecolor=CELL[cell], linewidth=1.0, zorder=3)
        ax.bar(x, [r["share_pct"] * r["decoded_pct"] / 100 for r in g], width=0.36, color=CELL[cell], edgecolor=CELL[cell], linewidth=1.0, zorder=4)
        for a, r in zip(x, g):
            ax.text(a, r["share_pct"] + 1.5, f"{r['decoded_pct']:.0f}%", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(list(groups.values())); ax.set_ylim(0, 118); ax.set_yticks([0, 25, 50, 75])
    ax.set_xlabel("Failed Code Blocks of Ten"); ylabel(ax, "Share of\nFailed TBs (%)", SIZE); narrow(ax); style(ax)
    inner_legend(ax, [("Macro", CELL["Macro Cell"]), ("Small", CELL["Small Cell"])], size=10.5, loc="upper left", ncol=1)
    save(fig, "mot_codeblocks")


def cells_axis(ax, cells=(4, 8, 12, 16, 20, 24), first=None):
    ax.set_xticks([first] * bool(first) + list(cells)); ax.set_xlabel("Cells per Server")


def server():
    from mot_numbers import server_data
    d = server_data()
    print("Figure 5(a), (d) and 6(c):", d["source"])
    # (a) the share of the failed TBs recovered before the deadline
    fig, ax = plt.subplots(figsize=(2.45, ROW4))
    for label, g in (("One GPU", 1), ("Four GPUs", 4)):
        c = sorted(d["recovered"][g])
        ax.plot(c, [d["recovered"][g][k] for k in c], color=GPUS[label], linewidth=2.4, marker="o", markersize=5)
    entries = [("One GPU", GPUS["One GPU"]), ("Four GPUs", GPUS["Four GPUs"])]
    if d["potential"]:                    # the share that the same recoveries decode when each of them ends in time (replay)
        ax.axhline(d["potential"], color=INK, linewidth=1.3, linestyle=DASH, zorder=2)
    # the control with the slots of the cells spread over the interval lies on the line of four GPUs (text only, MotSpreadDiffMax)
    ax.set_xlim(0, 25); ax.set_xticks([1, 8, 16, 24]); ax.set_ylim(0, 100 if d["potential"] else 82); ax.set_yticks([0, 25, 50])
    ax.set_xlabel("Cells per Server"); ylabel(ax, Y_RECOVERED, SIZE); narrow(ax); style(ax, grid="both")
    inner_legend(ax, entries, loc="upper right", ncol=1, size=10)
    save(fig, "mot_gpu")
    # (b) the failed TBs that one recovery decodes, by the L1 result of its slot: the same GPU time, another value (slot_value.py)
    k = load("mot", "slot_value_macro.json")["kinds"]
    rows = [("One TB,\nAll Blocks", k["one_every"]), ("One TB,\nSome Blocks", k["one_some"]), ("Two TBs", k["two"])]
    fig, ax = plt.subplots(figsize=(3.05, ROW4))
    y = np.arange(3)[::-1]
    bs = ax.barh(y, [r[1]["decoded_per_recovery"] for r in rows], height=0.6, color=[NRX_LIGHT, NRX, WAIT], zorder=3)
    for b, r, c in zip(bs, rows, (INK, "white", "white")):
        ax.text(b.get_width() + 0.04, b.get_y() + b.get_height() / 2, f"{b.get_width():.2f}", ha="left", va="center", fontsize=VALUE - 1)
        ax.text(0.04, b.get_y() + b.get_height() / 2, f"{r[1]['share_pct']:.0f}%", ha="left", va="center", fontsize=10, color=c, zorder=5)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=10, linespacing=0.95); ax.set_xlim(0, 1.75); ax.set_xticks([0, 0.5, 1, 1.5]); ax.set_xticklabels(["0", "0.5", "1", "1.5"])
    ax.set_xlabel("Decoded TBs per Recovery", fontsize=12); ax.xaxis.set_label_coords(0.3, -0.2); ax.tick_params(axis="x", labelsize=12); style(ax, grid="x")
    save(fig, "mot_slotvalue")
    # (c) one inference of the large NRx with one to four at once, against the time from the L1 result to the recovery deadline
    lanes = [r for r in load("n13_lanes.json")["large"] if r["lanes"] <= 4]
    fig, ax = plt.subplots(figsize=(2.35, ROW4))
    bs = ax.bar([r["lanes"] for r in lanes], [r["latency_ms_mean"] for r in lanes], width=0.6, color=NRX, zorder=3)
    for b in bs:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=VALUE - 1,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4}, zorder=4)
    budget = Timing.deadline - Timing.l1
    ax.axhline(budget, color=INK, linewidth=1.3, linestyle=DASH, zorder=2.5)
    ax.set_xlim(0.4, 4.6); ax.set_xticks([1, 2, 3, 4]); ax.set_ylim(0, 25); ax.set_yticks([0, 10, 20])
    ax.set_xlabel("Inferences at Once"); ylabel(ax, "Inference\nTime (ms)", SIZE); narrow(ax); style(ax)
    save(fig, "mot_lanes")
    # (d) late L1 results with one, two and four recoveries at once on every GPU
    fig, ax = plt.subplots(figsize=(2.65, ROW4))
    c = sorted(d["l1_only"])
    ax.plot(c, [max(d["l1_only"][k], 0.005) for k in c], color=CONV, linewidth=2.0, linestyle=DASH)
    for n, y in d["late"].items():
        c = sorted(y)
        ax.plot(c, [max(y[k], 0.005) for k in c], color=CONCURRENT[n], linewidth=2.3, marker="o", markersize=5)
    ax.set_yscale("log"); ax.set_ylim(0.005, 3000); ax.set_yticks([0.01, 0.1, 1, 10, 100]); ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off(); ax.set_xlim(3, 25); ax.set_xticks([4, 8, 16, 24])
    ax.set_xlabel("Cells per Server"); ylabel(ax, Y_LATE, SIZE); narrow(ax); style(ax, grid="both")
    inner_legend(ax, list(CONCURRENT.items()), size=10.5, title="Recoveries at Once", title_fontsize=10.5)
    save(fig, "mot_late")


def intro():
    """Figure 1 of the introduction (2026-12-14): two panels of Section 3 redrawn for the full text width (scale 0.51).
    (a) the grant time with the same recoveries (replay of macro cells, the data of the former Figure 4(a)),
    (b) late L1 results with zero to four recoveries at once on each of four GPUs (closed loop, the former Figure 5(d))."""
    import paper_numbers as pn
    lat = pn.latency_policies()
    rows = [("Conventional", lat["harq_only"], CONV), ("Recovery, Grant\nat L1 Result", lat["parallel"], GRANT_AT_L1),
            ("Recovery, Grant\nafter Recovery", lat["wait"], WAIT)]
    fig, ax = plt.subplots(figsize=(5.0, 2.3))
    y = np.arange(3)[::-1]
    bs = ax.barh(y, [r[1]["retx_per_100"] for r in rows], height=0.58, color=[r[2] for r in rows], zorder=3)
    for b in bs:
        ax.text(b.get_width() + 0.4, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}", ha="left", va="center",
                fontsize=13.5, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=13, linespacing=0.95)
    ax.set_xlim(0, 25); ax.set_xticks([0, 5, 10, 15, 20, 25]); ax.tick_params(axis="x", labelsize=13)
    ax.set_xlabel("Retransmissions per 100 TBs", fontsize=13.5)
    style(ax, grid="x")
    save(fig, "intro_grant")

    from mot_numbers import server_data
    d = server_data()
    series = [("0", d["l1_only"], CONV, None), ("1", d["late"]["1"], CONCURRENT["1"], "o"),
              ("2", d["late"]["2"], CONCURRENT["2"], "s"), ("4", d["late"]["4"], CONCURRENT["4"], "^")]
    label_y = {"4": 70, "2": 12, "1": 0.12, "0": 0.012}     # positions of the labels right of the panel (log scale)
    fig, ax = plt.subplots(figsize=(5.3, 2.3))
    for n, v, color, marker in series:
        c = sorted(v)
        val = [max(v[k], 0.005) for k in c]
        if marker is None:
            ax.plot(c, val, color=color, linewidth=2.0, linestyle=DASH)
        else:
            ax.plot(c, val, color=color, linewidth=2.4, marker=marker, markersize=6.5, zorder=3,
                    markerfacecolor="white" if n == "1" else color, markeredgewidth=1.6)
        ax.annotate("", xy=(24.3, val[-1]), xytext=(26.6, label_y[n]), annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 1.2, "shrinkA": 0, "shrinkB": 0,
                                "linestyle": DASH if marker is None else "-"})
        ax.text(26.9, label_y[n], n, color=color, fontsize=14, fontweight="bold", ha="left", va="center", clip_on=False)
        ax.text(28.4, label_y[n], f"({v[24]:.1f}%)" if v[24] >= 1 else f"({v[24]:.2f}%)", color=INK, fontsize=12.5,
                ha="left", va="center", clip_on=False)
    ax.set_yscale("log"); ax.set_ylim(0.007, 160); ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"]); ax.minorticks_off()
    ax.set_xlim(3, 25); ax.set_xticks([4, 8, 12, 16, 20, 24]); ax.tick_params(labelsize=13)
    ax.set_xlabel("Cells per Server", fontsize=13.5); ax.set_ylabel("Late L1 Results (%)", fontsize=13.5)
    style(ax, grid="y")
    fig.tight_layout(pad=0.3); fig.subplots_adjust(right=0.715)
    fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "intro_late.pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "intro_late.png"), dpi=220, metadata={"Software": None})
    plt.close(fig)
    print("wrote intro_late")


def selection():
    # (a) the NRx trained without and with interference, macro and small cells
    fig, ax = plt.subplots(figsize=(3.6, ROW4))
    inr = [0, 3, 6, 10]
    colors = {"Without": "#e07b39", "With": "#8a3d0f"}
    for cell, ls, mk in (("uma", "-", "o"), ("umi", (0, (2, 1.2)), "s")):
        for label, names in (("Without", [f"irc_{cell}_v3"] + [f"ici_{cell}_inr{x}" for x in inr[1:]]),
                             ("With", [f"ici_{cell}_v3_iciaware"] + [f"ici_{cell}_inr{x}_iciaware" for x in inr[1:]])):
            y = [merged([n])["resends_per_100"] / merged([n], "ours")["resends_per_100"] for n in runs(*names)]
            ax.plot(inr, y, color=colors[label], linewidth=2.2, linestyle=ls, marker=mk, markersize=4.5)
    ax.set_xlim(-0.6, 10.6); ax.set_xticks(inr); ax.set_xticklabels(["None", "3", "6", "10"])
    ax.set_ylim(0.9, 4.1); ax.set_yticks([1, 2, 3])
    ax.set_xlabel("Interference (dB)"); ylabel(ax, Y_REDUCTION, SIZE); narrow(ax); style(ax, grid="both")
    line = lambda c, ls, mk: plt.Line2D([], [], color=c, linewidth=2.2, linestyle=ls, marker=mk, markersize=4)
    hs = [line(colors["Without"], "-", None), line(colors["With"], "-", None), line(INK, "-", "o"), line(INK, (0, (2, 1.2)), "s")]
    ax.legend(hs, ["Trained Without", "Trained With", "Macro", "Small"], loc="upper center", ncol=2, fontsize=9.5, frameon=False, borderpad=0.1,
              borderaxespad=0.1, handlelength=1.5, handletextpad=0.4, columnspacing=0.8, labelspacing=0.2)
    save(fig, "mot_interference")
    # (b) every iteration count (4 to 8) as one point: the time of the recovery (99th percentile, one cell on one GPU) against the failed
    # TBs decoded; three and four users at MCS 10 and Eb/No points at which the L1 fails a similar share
    from mot_numbers import users_decoded
    n36, n38, design = load("n36", "summary.json"), load("n38", "summary.json"), load("mot", "design.json")
    its = [4, 5, 6, 7, 8]
    two = design["macro"]["decoded_by_iterations_pct"]
    points = {"2 Users": [(n38[str(i)]["path_p99_ms"], two[str(i)]) for i in its if str(i) in two]}
    for u in (3, 4):
        by = users_decoded(u)[0]
        points[f"{u} Users"] = [(n36[f"u{u}_it{i}"]["path_p99_ms"], by[i]) for i in its if i in by]
    fig, ax = plt.subplots(figsize=(3.5, ROW4))
    for u, p in points.items():
        ax.plot([a for a, _ in p], [b for _, b in p], color=USERS[u], linewidth=2.3, marker="o", markersize=5, zorder=3)
        for (a, b), t in ((p[0], "4" if len(p) == 5 else "5"), (p[-1], "8")):
            ax.text(a, b - 4 if t != "8" else b + 4, t, ha="center", va="top" if t != "8" else "bottom", fontsize=10)
    ax.axvline(Timing.deadline - Timing.l1, color=INK, linewidth=1.3, linestyle=DASH, zorder=2)
    ax.set_xlim(3, 12); ax.set_xticks([4, 6, 8, 10, 12]); ax.set_ylim(0, 98); ax.set_yticks([0, 25, 50, 75])
    ax.set_xlabel("Recovery Time (ms)"); ylabel(ax, Y_DECODED, SIZE); narrow(ax); style(ax, grid="both")
    inner_legend(ax, [(k.split()[0], c) for k, c in USERS.items()], size=10.5, title="Users", title_fontsize=10.5, loc="upper left")
    save(fig, "mot_iterdecoded")
    # (c) the same simple execution as Figure 5(a) with three iteration counts on four GPUs
    from mot_numbers import server_data
    data = server_data()["iterations"]
    fig, ax = plt.subplots(figsize=(3.3, ROW4))
    for i, y in data.items():
        ax.plot(sorted(y), [y[c] for c in sorted(y)], color=ITERS[i], linewidth=2.3, marker="o", markersize=5)
    ax.set_xlim(3, 25); ax.set_xticks([4, 8, 16, 24]); ax.set_ylim(0, 82); ax.set_yticks([0, 25, 50])
    ax.set_xlabel("Cells per Server"); ylabel(ax, Y_RECOVERED, SIZE); narrow(ax); style(ax, grid="both")
    inner_legend(ax, list(ITERS.items()), size=10.5, title="Iterations", title_fontsize=10.5)
    save(fig, "mot_iterload")


if __name__ == "__main__":
    os.chdir(os.path.dirname(RES))        # paper_numbers.py reads results/ relative to the repository root
    for f in sys.argv[1:] or ("intro", "receivers", "grant", "server", "selection"):
        {"intro": intro, "receivers": receivers, "grant": grant, "server": server, "selection": selection}[f]()

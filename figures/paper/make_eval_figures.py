#!/usr/bin/env python3
"""Data panels of the Evaluation of the Reverb paper, in the style of make_paper_figures.py (its style, save, legend and
bar helpers, one PDF and a PNG preview per panel, one colour per entity).  Reverb is the first bar of every group and
the number above a baseline bar is its multiple of Reverb.  Every value is read from the stored results.

  RESULT_SUFFIX=_f35 N16_SUFFIX=d110_f35 python3 figures/paper/make_eval_figures.py      (from the repository root)

  eval_retx, eval_lost   retransmissions per 100 TBs and TBs lost after four transmissions: Reverb (waiting for every
                         recovery), AI-for-RAN and the conventional receiver; macro cell, blocked and direct path of the
                         macro cell, small cell (N3, N1)
  eval_speed             retransmission reduction of Reverb at 3, 30 and 120 km/h, macro and small cell
  eval_delay_cdf         delivery time of the failed TBs of a macro cell: conventional, Reverb with Latency-Neutral and
                         with Full Wait (src/sim/harq_latency.py, the timing of src/analysis/paper_numbers.py)
  eval_delay_retx        retransmissions per 100 TBs of the same three
  eval_la, eval_la_small throughput of Reverb and AI-for-RAN under outer-loop link adaptation (target block error rate
                         10%) as a multiple of the conventional receiver, by SNR, macro and small cell (N6)
  eval_gpu_four, eval_gpu_one   failed TBs recovered before the deadline by cells per server, four GPUs and one GPU,
                         Reverb and the schedulers it is compared with (N16, S1)
  eval_gpu_l1            late L1 results (TBs whose L1 result comes after the L1 deadline) with four GPUs: Conventional,
                         Reverb, two and four recoveries at once per GPU
  eval_gpu_deadline      failed TBs recovered by the recovery deadline, one GPU with 4 cells and four GPUs with 16 cells
  eval_gpu_effect, eval_gpu_goodput   retransmission reduction and throughput under link adaptation by cells per server
                         with only the recoveries that finish on time (results/server_effect<suffix>.json)
  eval_pair_macro, eval_pair_small   retransmissions per 100 TBs with a random partner and with the best partner among
                         4-32 candidates by MMSE sum rate, macro and small cell (N20, U2); dashed: Reverb, random partner
  eval_rx_retx           retransmissions per 100 TBs of a macro cell with each receiver in the L1 and in the recovery path
                         (paper_numbers.discussion: Reverb, Reverb with the real-time NRx as the L1, the real-time NRx
                         as the recovery receiver, AI-for-RAN, the conventional receiver)
  eval_rx_runs           recovery runs per 100 TBs of Reverb with the conventional L1 and with the real-time NRx as the L1
  eval_rx_bound          failed TBs of the LMMSE receiver that K-best detection, the large NRx and K-best detection with the
                         true channel decode, four (n5) and eight (n4b_eval_s30_uma) receive antennas, macro cell
  eval_iter_path, eval_iter_decoded, eval_iter_server   the large NRx for three and four users with 4-8 iterations:
                         recovery path, decoded failures, and recovered on time with four users on four GPUs (N35, N36)
  eval_iter_two          two users on four GPUs with 6 and 5 iterations: recovered on time by cells as a multiple of
                         eight iterations (N38)
  eval_iter_tdd          late L1 results with DDSUU on four GPUs: Reverb with the fallback, without it, Conventional (N37)
  eval_effect_legend, eval_delay_legend, eval_gpu_legend, eval_rx_legend, eval_rx_bound_legend   legend strips (two rows of Figure 13)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_paper_figures as base  # noqa: E402
from make_paper_figures import plt, style, save, merged, runs, CELL, CONV, RX, GPUS, VALUE, LEGEND, PANEL, PANEL4, RES  # noqa: E402
from make_paper_figures import (ylabel, TRUE, Y_RETX, Y_LOST, Y_DELIVERED, Y_DECODED, Y_RECOVERED, Y_REDUCTION,  # noqa: E402
                                Y_LATE)

REVERB = "#c4561d"
SCHEME = {"Reverb": REVERB, "AI-for-RAN": RX["Real-Time NRx"], "Conventional": CONV}
WAITS = {"Reverb, Full Wait": REVERB, "Reverb, Latency-Neutral": "#ee9b63", "Conventional": CONV}
# the schemes of Section 5.6: Reverb, each with one choice of Recovery Scheduler changed, and Conventional (no recovery)
SCHED = {"Reverb": REVERB, "All TBs Before CRC": "#7b5ea7", "All TBs Before CRC, Without Rejection": "#c9b8e6",
         "Reverb Without Rejection": "#3d5a80", "Two Recoveries per GPU": "#b23a6f", "Four Recoveries per GPU": "#e8a3c4",
         "Conventional": CONV}
N16 = base.N16 or "d110_f35"
ARRIVAL = "arrivalpred60arrivalmargin015"   # paper_numbers.ARRIVAL: the Reverb runs of Figure 14 (a)-(c)
CARRIER = N16[N16.index("_"):] if "_" in N16 else ""


def existing(names):
    """The runs of a condition that have finished (results/<name>.json); missing seeds are reported, not invented."""
    have = [n for n in names if os.path.exists(os.path.join(RES, f"{n}.json"))]
    for n in names:
        if n not in have:
            print("  not yet:", n)
    return have


def multiples(ax, bars_by_label, ours, top, fmt="{:.1f}×", step=0.09):
    """Directly above each baseline bar, its value as a multiple of Reverb's bar in the same group; a label that would
    overlap the label to its left (bars of about the same height) moves up by one text line."""
    pad, line = 0.02 * top, step * top
    for j, r in enumerate(ours):
        y_prev = -np.inf
        for label, bs in bars_by_label.items():
            if label == "Reverb":
                continue
            b = bs[j]
            v = b.get_height()
            y = max(v + pad, y_prev + line)
            ax.text(b.get_x() + b.get_width() / 2, y, fmt.format(v / r), ha="center", va="bottom", fontsize=VALUE - 2.5)
            y_prev = y


def grouped(ax, groups, series, colors, width=0.3):
    out = {}
    n = len(series)
    for i, (label, vals) in enumerate(series.items()):
        x = np.arange(len(groups)) + (i - (n - 1) / 2) * width
        out[label] = ax.bar(x, vals, width=width * 0.92, color=colors[label], zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    return out


EFFECT = {   # condition: runs of the condition (different seeds)
    "Macro\nCell": ("n3_uma_v3_cb", "n3_uma_v3_more"),
    "Blocked\nPath": ("n3_uma_nlos_v3", "n3_uma_nlos_more"),
    "Direct\nPath": ("n3_uma_los_v3", "n3_uma_los_more"),
    "Small\nCell": ("n1_umi_v3_cb",),
}
SPEED = {"3": (("n3_uma_v3_cb", "n3_uma_v3_more"), ("n1_umi_v3_cb",)),
         "30": (("n3_uma_v30", "n3_uma_v30_more"), ("n1_umi_v30",)),
         "120": (("n3_uma_v120", "n3_uma_v120_more"), ("n3_umi_v120",))}


def effect():
    st = {}
    for g, names in EFFECT.items():
        have = existing(runs(*names))
        st[g] = {s: merged(have, k) for s, k in (("Reverb", "ours"), ("AI-for-RAN", "ai_for_ran"),
                                                  ("Conventional", "ai_and_ran"))}
    for key, name, ylab, top in (("resends_per_100", "eval_retx", Y_RETX, 42),
                                 ("residual_after_all_pct", "eval_lost", Y_LOST, 6)):
        fig, ax = plt.subplots(figsize=PANEL)
        series = {s: [st[g][s][key] for g in st] for s in SCHEME}
        bs = grouped(ax, list(st), series, SCHEME)
        multiples(ax, bs, series["Reverb"], top)
        ax.set_ylim(0, top)
        ylabel(ax, ylab)
        ax.tick_params(axis="x", labelsize=10.5)
        style(ax)
        save(fig, name)
    fig, ax = plt.subplots(figsize=PANEL)
    x = np.arange(len(SPEED))
    for i, label in enumerate(CELL):
        y = []
        for sp, cells in SPEED.items():
            have = existing(runs(*cells[i]))
            y.append(merged(have, "ai_and_ran")["resends_per_100"] / merged(have, "ours")["resends_per_100"])
        ax.plot(x, y, color=CELL[label], linewidth=2.4, marker="o", markersize=6)
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 0.12, f"{yi:.1f}×", ha="center", va="bottom", fontsize=VALUE - 1)
    ax.set_xticks(x)
    ax.set_xticklabels(list(SPEED))
    ax.set_xlim(-0.4, len(SPEED) - 0.6)
    ax.set_ylim(1, 3)
    ax.set_yticks([1, 2, 3])
    ax.set_xlabel("Speed (km/h)")
    ylabel(ax, Y_REDUCTION)
    style(ax, grid="both")
    save(fig, "eval_speed")
    entries = list(SCHEME.items()) + list(CELL.items())
    base.legend("eval_effect_legend", entries, width=9.6)


GRANT_AT_L1 = "#d9b38c"   # the same recoveries of Reverb with the grant at the L1 result (no Recovery Gate)


def delay():
    sys.path.insert(0, os.path.join(base.ROOT, "src", "analysis"))
    import paper_numbers as pn   # its trace loader and timing: the panels show the numbers of numbers.tex
    from harq_latency import simulate
    conv, rec, steps, conv_steps, cand = pn.load_traces(pn.MACRO_SETS)
    res = {}
    for label, pol in (("Conventional", "harq_only"), ("Reverb, Latency-Neutral", "select_cb5"),
                       ("Reverb, Full Wait", "wait")):
        done, tx = simulate(conv, rec, conv_steps if pol == "harq_only" else steps, cand, pol, "DDDSU", pn.Timing, l1_steps=conv_steps)
        res[label] = (done[~conv], 100.0 * (tx - 1).sum() / len(tx))
    # the same recoveries without Recovery Gate: every failed TB receives the grant at the L1 result (Section 5.2)
    done, tx = simulate(conv, rec, steps, cand, "parallel", "DDDSU", pn.Timing, l1_steps=conv_steps)
    res["Grant at L1 Result"] = (done[~conv], 100.0 * (tx - 1).sum() / len(tx))
    # Full Wait without the recovery of retransmissions: only the first transmission is recovered (Section 5.4)
    done, tx = simulate(conv, rec, conv_steps, cand, "wait", "DDDSU", pn.Timing, l1_steps=conv_steps)
    res["First Transmission Only"] = (done[~conv], 100.0 * (tx - 1).sum() / len(tx))
    fig, ax = plt.subplots(figsize=PANEL4)
    for label in ("Conventional", "Reverb, Latency-Neutral", "Reverb, Full Wait"):
        d = np.sort(res[label][0])
        fin = np.isfinite(d)
        x = np.concatenate([[0], np.repeat(d[fin], 2), [55]])
        y = np.concatenate([[0, 0], np.repeat(np.arange(1, fin.sum() + 1) / d.size * 100, 2)])[:x.size]
        ax.plot(x, y, color=WAITS[label], linewidth=2.2)
    ax.set_xlim(0, 50)   # the last retransmissions end near 45 ms (40 cut the tail before 2026-11-08)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Delivery Time (ms)")
    ylabel(ax, Y_DELIVERED)
    style(ax, grid="both")
    save(fig, "eval_delay_cdf")

    fig, ax = plt.subplots(figsize=PANEL4)
    order = ["Reverb, Full Wait", "First Transmission Only", "Reverb, Latency-Neutral", "Grant at L1 Result", "Conventional"]
    names = ["Full Wait", "First Transmission\nOnly", "Latency-Neutral", "Grant at\nL1 Result", "Conventional"]
    colors = {**WAITS, "Grant at L1 Result": GRANT_AT_L1, "First Transmission Only": "white"}
    vals = [res[k][1] for k in order]
    y = np.arange(len(order))[::-1]          # horizontal bars: the names stay readable at the panel size
    bs = ax.barh(y, vals, height=0.66, color=[colors[k] for k in order], zorder=3)
    bs[1].set_hatch("////"); bs[1].set_edgecolor(WAITS["Reverb, Full Wait"]); bs[1].set_linewidth(0.9)
    for b, v in zip(bs, vals):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}", ha="left", va="center", fontsize=VALUE - 2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10, linespacing=0.95)
    ax.set_xlim(0, 28)
    ax.set_xticks([0, 10, 20])
    ax.set_xlabel("Retransmissions\nper 100 TBs", fontsize=11, linespacing=1.0)
    style(ax, grid="x")
    save(fig, "eval_delay_retx")

    for name, run in (("eval_la", "n6_uma_v3"), ("eval_la_small", "n6_umi_v3")):
        import json
        olla = json.load(open(os.path.join(RES, f"{run}{base.SUFFIX}_olla.json")))["results"]
        snr = sorted({int(float(k.split("_")[0][3:])) for k in olla})
        fig, ax = plt.subplots(figsize=PANEL4)
        for label, key in (("Reverb", "ours"), ("AI-for-RAN", "ai_for_ran")):
            y = [olla[f"snr{x}_target0.1"][key]["goodput_vs_ai_and_ran"] for x in snr]
            ax.plot(snr, y, color=SCHEME[label], linewidth=2.4, marker="o", markersize=6)
        ax.axhline(1, color=CONV, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
        ax.set_xticks(snr)
        ax.set_ylim(0.9, 1.6)
        ax.set_yticks([1.0, 1.2, 1.4, 1.6])
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("Throughput (×)", fontsize=13)
        style(ax, grid="both")
        save(fig, name)
    base.legend("eval_delay_legend", list(WAITS.items()) + [("AI-for-RAN", SCHEME["AI-for-RAN"])], width=10.4)


def runtime_rows():
    """Recovered share of failed TBs and L1 blocks past 4 ms per (policy tag, cells), mean over seeds, from
    results/n16_summary.txt (src/analysis/n16_summary.py)."""
    rec, late = {}, {}
    for line in open(os.path.join(RES, "n16_summary.txt")):
        f = line.split()
        if len(f) < 11 or not f[1].isdigit():
            continue
        rec.setdefault(f[0], {}).setdefault(int(f[2]), []).append(float(f[9]))
        late.setdefault(f[0], {}).setdefault(int(f[2]), []).append(float(f[3]))
    mean = lambda d: {t: {c: float(np.mean(v)) for c, v in cs.items()} for t, cs in d.items()}
    return mean(rec), mean(late)


def gpu():
    rec, late = runtime_rows()

    def tag(policy, gpus, extra=""):
        p = {"Reverb": "allb68", "All TBs Before CRC": "parab68", "All TBs Before CRC, Without Rejection": "parb68",
             "Reverb Without Rejection": "allb68", "Two Recoveries per GPU": "allb68", "Four Recoveries per GPU": "allb68",
             "Conventional": "offb68"}[policy]
        x = {"Reverb Without Rejection": "admit0", "Two Recoveries per GPU": "l2", "Four Recoveries per GPU": "l4",
             "Reverb": ARRIVAL}.get(policy, "")      # Reverb: the rejection at the L1 result of Section 4.3
        return f"{p}{'g4' if gpus == 4 else ''}{N16}{x}"

    shown = ["Reverb", "All TBs Before CRC", "All TBs Before CRC, Without Rejection", "Reverb Without Rejection",
             "Two Recoveries per GPU"]
    for name, gpus, ticks in (("eval_gpu_four", 4, [4, 8, 12, 16, 20, 24]), ("eval_gpu_one", 1, [1, 2, 4, 6, 8])):
        fig, ax = plt.subplots(figsize=PANEL4)
        for label in reversed(shown):      # Reverb drawn last, on top
            r = rec[tag(label, gpus)]
            cells = sorted(r)
            ax.plot(cells, [r[c] for c in cells], color=SCHED[label], linewidth=2.6 if label == "Reverb" else 2.0,
                    marker="o", markersize=5, zorder=4 if label == "Reverb" else 3)
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0] - 0.6, ticks[-1] + 0.6)
        ax.set_ylim(0, 55)
        ax.set_yticks([0, 25, 50])
        ax.set_xlabel("Cells per Server")
        ylabel(ax, Y_RECOVERED)
        style(ax, grid="both")
        save(fig, name)

    fig, ax = plt.subplots(figsize=PANEL4)
    for label in ("Conventional", "Four Recoveries per GPU", "Two Recoveries per GPU", "Reverb"):
        r = late[tag(label, 4)]
        cells = sorted(r)
        ax.plot(cells, [max(r[c], 0.005) for c in cells], color=SCHED[label], linewidth=2.6 if label == "Reverb" else 2.0,
                marker="o", markersize=5)
    ax.set_yscale("log")
    ax.set_ylim(0.005, 100)
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_xticks([4, 8, 12, 16, 20, 24])
    ax.set_xlim(3.4, 24.6)
    ax.set_xlabel("Cells per Server")
    ylabel(ax, Y_LATE)
    style(ax, grid="both")
    save(fig, "eval_gpu_l1")

    fig, ax = plt.subplots(figsize=PANEL4)
    dl = [90, 100, 110, 120, 130]
    for label, gpus, cells, ytext in (("One GPU", 1, 4, 14.5), ("Four GPUs", 4, 16, 26.5)):
        y = [rec[f"allb68{'g4' if gpus == 4 else ''}d{d}{CARRIER}{ARRIVAL}"][cells] for d in dl]
        ax.plot([d / 10 for d in dl], y, color=GPUS[label], linewidth=2.4, marker="o", markersize=5)
        ax.text(13.1, ytext, f"{label}, {cells} Cells", ha="right", va="center", fontsize=VALUE - 1, color=base.INK)
    ax.set_xticks([9, 10, 11, 12, 13])
    ax.set_xlim(8.7, 13.3)
    ax.set_ylim(0, 30)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel("Recovery Deadline (ms)", fontsize=11.5)
    ylabel(ax, Y_RECOVERED)
    style(ax, grid="both")
    save(fig, "eval_gpu_deadline")

    # server level: the trace-driven gains with only the recoveries that finish on time (src/analysis/server_effect.py)
    eff = json.load(open(os.path.join(RES, f"server_effect{base.SUFFIX}.json")))
    conv = eff["conventional"]["retx_per_100"]
    every = eff["rows"]["every_recovery"]
    for name, key, ylab, ref in (("eval_gpu_effect", "retx", Y_REDUCTION, conv / every["retx_per_100"]),
                                 ("eval_gpu_goodput", "goodput", "Throughput (×)", every["goodput_gain_la"])):
        fig, ax = plt.subplots(figsize=PANEL4)
        for label, gpus in (("One GPU", "one"), ("Four GPUs", "four")):
            rows = sorted((r for k, r in eff["rows"].items() if r.get("gpus") == gpus), key=lambda r: r["cells"])
            y = [conv / r["retx_per_100"] if key == "retx" else r["goodput_gain_la"] for r in rows]
            ax.plot([r["cells"] for r in rows], y, color=GPUS[label], linewidth=2.4, marker="o", markersize=5)
            # direct labels: one GPU right of its last point, four GPUs above its curve at 12 cells
            if gpus == "one":   # right of its last point (white box over the dotted line), or below the dotted line
                ax.text(rows[-1]["cells"] + 0.7, y[-1] + 0.02 if key == "retx" else 0.995, label, ha="left",
                        va="center" if key == "retx" else "top", fontsize=VALUE - 2.5, color=base.INK, zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
            else:
                ya = y[[r["cells"] for r in rows].index(12)]
                ax.text(12.4, ya + (0.12 if key == "retx" else 0.03), label, ha="left", va="bottom",
                        fontsize=VALUE - 2, color=base.INK)
        ax.axhline(ref, color=REVERB, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
        ax.axhline(1, color=CONV, linewidth=1.2, linestyle=(0, (2, 2)), zorder=2)
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
        ax.set_xlim(0, 25)
        ax.set_ylim(0.9, 2.5 if key == "retx" else 1.4)
        ax.set_yticks([1.0, 1.5, 2.0, 2.5] if key == "retx" else [1.0, 1.1, 1.2, 1.3, 1.4])
        ax.set_xlabel("Cells per Server")
        ylabel(ax, ylab)
        style(ax, grid="both")
        save(fig, name)

    entries = [(k, SCHED[k]) for k in shown + ["Four Recoveries per GPU", "Conventional"]]
    fig = plt.figure(figsize=(10.5, 1.0))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in entries]
    fig.legend(handles, [k for k, _ in entries], loc="center", ncol=3, fontsize=LEGEND, borderpad=0.15,
               columnspacing=1.6, handlelength=1.3)
    for ext, kw in (("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
                    ("png", {"dpi": 220, "metadata": {"Software": None}})):
        fig.savefig(os.path.join(base.OUT, f"eval_gpu_legend.{ext}"), **kw)
    plt.close(fig)
    print("wrote eval_gpu_legend")


PAIR = {"Macro Cell": "p2b_uma_u", "Small Cell": "p2b_u"}   # random partner (8 users) and the best partner by sum rate
PAIR_CANDIDATES = [4, 8, 16, 32]


def pairing():
    """Retransmissions per 100 TBs with a random partner and with the best partner among 4-32 candidates by MMSE sum rate
    (N20/U2): Reverb, AI-for-RAN and the conventional receiver; the dashed line is Reverb with a random partner."""
    for (cell, pre), name in zip(PAIR.items(), ("eval_pair_macro", "eval_pair_small")):
        groups, sets = ["Random"], [f"{pre}8_random"]
        for k in PAIR_CANDIDATES:
            if existing(runs(f"{pre}{k}_pf")):
                groups.append(f"Best\nof {k}")
                sets.append(f"{pre}{k}_pf")
        series = {s: [merged(runs(n), k)["resends_per_100"] for n in sets]
                  for s, k in (("Reverb", "ours"), ("AI-for-RAN", "ai_for_ran"), ("Conventional", "ai_and_ran"))}
        fig, ax = plt.subplots(figsize=PANEL)
        bs = grouped(ax, groups, series, SCHEME, width=0.27)
        top = 24 if cell == "Macro Cell" else 22
        multiples(ax, bs, series["Reverb"], top, step=0.12)   # stacked labels of bars of about the same height stay apart
        ax.axhline(series["Reverb"][0], color=REVERB, linewidth=1.4, linestyle=(0, (4, 3)), zorder=2)
        ax.set_ylim(0, top)
        ax.set_yticks([0, 10, 20])
        ylabel(ax, Y_RETX)
        ax.tick_params(axis="x", labelsize=10.5)
        style(ax)
        save(fig, name)
    base.legend("eval_pair_legend", list(SCHEME.items()), width=6.4)

PLACE = {"Reverb": REVERB, "Reverb on AI-for-RAN": "#5b8c5a", "Reverb, Real-Time NRx as Recovery Receiver": "#c99a2e",
         "AI-for-RAN": RX["Real-Time NRx"], "Conventional": CONV}


def receivers():
    """Section 5.3: the receivers in the L1 and in the recovery path (macro traces, every recovery on time), the recovery
    runs of each L1, and the share of the failed TBs that the large NRx decodes against the bound with four and eight
    receive antennas."""
    import paper_numbers as pn
    v, raw = pn.discussion()
    vals = {"Reverb": raw["large_recovery_retx_per_100"], "Reverb on AI-for-RAN": raw["combo_retx_per_100"],
            "Reverb, Real-Time NRx as Recovery Receiver": raw["small_recovery_retx_per_100"], "AI-for-RAN": raw["ai_for_ran_retx_per_100"],
            "Conventional": raw["conventional_retx_per_100"]}
    fig, ax = plt.subplots(figsize=PANEL)
    bs = ax.bar(range(len(vals)), list(vals.values()), width=0.72, color=[PLACE[k] for k in vals], zorder=3)
    for i, (k, b) in enumerate(zip(vals, bs)):
        txt = f"{b.get_height():.1f}" if i == 0 else f"{b.get_height() / vals['Reverb']:.1f}×"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, txt, ha="center", va="bottom", fontsize=VALUE - 2.5)
    ax.set_xticks([])
    ax.set_ylim(0, 26)
    ylabel(ax, Y_RETX)
    style(ax)
    save(fig, "eval_rx_retx")

    fig, ax = plt.subplots(figsize=PANEL)
    runs_ = {"Reverb": raw["recovery_runs_per_100_conv_l1"], "Reverb on AI-for-RAN": raw["recovery_runs_per_100_small_l1"]}
    xs = [0, 1.4]
    bs = ax.bar(xs, list(runs_.values()), width=0.62, color=[PLACE[k] for k in runs_], zorder=3)
    for b in bs:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=VALUE - 1)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Reverb", "Reverb on\nAI-for-RAN"], fontsize=10)
    ax.set_xlim(-0.6, 2.0)
    ax.set_ylim(0, 25)
    ylabel(ax, "Recovery Runs\nper 100 TBs")
    style(ax)
    save(fig, "eval_rx_runs")

    four = [json.load(open(os.path.join(RES, f"{n}.json"))) for n in runs("n5_uma_v3", "n5_uma_more1", "n5_uma_more2", "n5_uma_more3")]
    w = np.array([r["fail_pct"]["baseline_lslin_lmmse"] * r["slots"] for r in four])
    eight = json.load(open(os.path.join(RES, f"n4b_eval_s30_uma{base.SUFFIX}.json")))["recovers_pct_of_conventional_failures"]
    small = [json.load(open(os.path.join(RES, f"{n}.json"))) for n in existing(runs("n5_umi_v3", "n5_umi_more1", "n5_umi_more2"))]
    ws = np.array([r["fail_pct"]["baseline_lslin_lmmse"] * r["slots"] for r in small])
    keys = {"K-Best Detection": "baseline_lmmse_kbest", "Large NRx": "nrx", TRUE: "baseline_perf_csi_kbest"}
    mean = lambda rs, wt, k: float(np.dot(wt, [r["recovers_pct_of_conventional_failures"][k] for r in rs]) / wt.sum())
    groups = ["Macro,\n4 RX", "Small,\n4 RX", "Macro,\n8 RX"] if small else ["Macro,\n4 RX", "Macro,\n8 RX"]
    series = {k: [mean(four, w, s)] + ([mean(small, ws, s)] if small else []) + [eight[s]] for k, s in keys.items()}
    fig, ax = plt.subplots(figsize=PANEL)
    colors = {"K-Best Detection": RX["K-Best Detection"], "Large NRx": RX["Large NRx"], TRUE: "white"}
    out = grouped(ax, groups, series, colors, width=0.27)
    ax.tick_params(axis="x", labelsize=10.5)
    for b in out[TRUE]:
        b.set_hatch("////"); b.set_edgecolor(base.BOUND); b.set_linewidth(0.8)
    for label, bs in out.items():
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=VALUE - 3)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ylabel(ax, Y_DECODED)
    style(ax)
    save(fig, "eval_rx_bound")
    # antennas and users (paper_numbers.USERS): the large NRx fine-tuned for one to four users against K-best detection
    # with the LMMSE estimate and with the true channel, each as a share of the LMMSE failures of its run
    table = pn.users_table()
    for name, ant in (("eval_rx_users_four", "Four"), ("eval_rx_users_eight", "Eight")):
        rows = table[ant]
        us = sorted(rows)
        series = {k: [rows[u][s] for u in us] for k, s in (("K-Best Detection", "kbest"), ("Large NRx", "nrx"), (TRUE, "true"))}
        fig, ax = plt.subplots(figsize=PANEL)
        out = grouped(ax, [str(u) for u in us], series, colors, width=0.27)
        for b in out[TRUE]:
            b.set_hatch("////"); b.set_edgecolor(base.BOUND); b.set_linewidth(0.8)
        for label, bs in out.items():
            for b in bs:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=VALUE - 3)
        ax.set_xlim(-0.6, len(us) - 0.4)
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 50, 100])
        ax.set_xlabel("Users per Slot")
        ylabel(ax, Y_DECODED)
        style(ax)
        save(fig, name)
    # two strips: the systems of (a) and (b) in two rows, and the receivers of (c)-(e) with the hatched bound
    items = list(PLACE.items())
    strips = (("eval_rx_legend", [(k, plt.Rectangle((0, 0), 1, 1, color=c)) for k, c in items], 3, 0.72),
              ("eval_rx_bound_legend", [(k, plt.Rectangle((0, 0), 1, 1, color=RX[k])) for k in ("K-Best Detection", "Large NRx")]
               + [(TRUE, plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=base.BOUND, hatch="////", linewidth=0.8))],
               3, 0.38))
    for name, entries, ncol, height in strips:
        fig = plt.figure(figsize=(10.4, height))
        fig.legend([h for _, h in entries], [k for k, _ in entries], loc="center", ncol=ncol, fontsize=LEGEND,
                   borderpad=0.15, columnspacing=1.6, handlelength=1.3, frameon=False)
        for ext, kw in (("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
                        ("png", {"dpi": 220, "metadata": {"Software": None}})):
            fig.savefig(os.path.join(base.OUT, f"{name}.{ext}"), **kw)
        plt.close(fig)
        print("wrote", name)


AI_RATES = {"Without AI": "#c4561d", "AI, 4 Requests per Second per GPU": "#e8955a",
            "AI, 8 Requests per Second per GPU": "#f3c9a4"}


def ai():
    """N22: failed TBs recovered with AI inference on the same GPUs (static MPS share 60%) against the runs without AI,
    four GPUs and one GPU, and the AI requests within the SLO with and without recovery (results/n22_summary.json)."""
    n22 = json.load(open(os.path.join(RES, "n22_summary.json")))["rows"]
    rec, _ = runtime_rows()
    for name, g, cells in (("eval_ai_four", 4, [8, 16, 24]), ("eval_ai_one", 1, [1, 2, 4])):
        fig, ax = plt.subplots(figsize=PANEL4)
        base_tag = f"allb68{'g4' if g == 4 else ''}{N16}{ARRIVAL}"
        ax.plot(cells, [rec[base_tag][c] for c in cells], color=AI_RATES["Without AI"], linewidth=2.6, marker="o", markersize=5)
        for label, rate in (("AI, 4 Requests per Second per GPU", 4), ("AI, 8 Requests per Second per GPU", 8)):
            ax.plot(cells, [n22[f"all_g{g}_r{rate}_c{c}"]["recovered_pct"] for c in cells], color=AI_RATES[label],
                    linewidth=2.2, marker="o", markersize=5)
        ax.set_xticks(cells)
        ax.set_xlim(cells[0] - 0.08 * (cells[-1] - cells[0]), cells[-1] + 0.08 * (cells[-1] - cells[0]))
        ax.set_ylim(0, 50)
        ax.set_yticks([0, 25, 50])
        ax.set_xlabel("Cells per Server")
        ylabel(ax, Y_RECOVERED)
        style(ax, grid="both")
        save(fig, name)
    fig, ax = plt.subplots(figsize=PANEL4)
    cells = [8, 16, 24]
    for label, rate in (("AI, 4 Requests per Second per GPU", 4), ("AI, 8 Requests per Second per GPU", 8)):
        for pol, ls in (("all", "-"), ("off", (0, (4, 3)))):
            ax.plot(cells, [n22[f"{pol}_g4_r{rate}_c{c}"]["ai_within_slo_pct"] for c in cells], color=AI_RATES[label],
                    linewidth=2.2, linestyle=ls, marker="o" if pol == "all" else None, markersize=5)
    ax.set_xticks(cells)
    ax.set_xlim(6.7, 25.3)
    ax.set_ylim(80, 101)
    ax.set_yticks([80, 90, 100])
    ax.set_xlabel("Cells per Server")
    ylabel(ax, "AI Requests\nwithin SLO (%)")
    style(ax, grid="both")
    save(fig, "eval_ai_slo")
    # N28: the MPS share of the AI process against the rejected AI requests with recovery, four GPUs and 24 cells
    full = json.load(open(os.path.join(RES, "n22_summary.json")))
    if "m80" in full.get("ai_share", {}):
        fig, ax = plt.subplots(figsize=PANEL4)
        shares = [60, 70, 80]
        for label, rate in (("AI, 4 Requests per Second per GPU", 4), ("AI, 8 Requests per Second per GPU", 8)):
            k = f"all_g4_r{rate}_c24"
            vals = [n22[k]["ai_rejected_pct"]] + [full["ai_share"][f"m{m}"][k]["ai_rejected_pct"] for m in (70, 80)]
            ax.plot(shares, vals, color=AI_RATES[label], linewidth=2.2, marker="o", markersize=5)
        ax.set_xticks(shares)
        ax.set_xlim(57, 83)
        ax.set_ylim(0, 10)
        ax.set_yticks([0, 5, 10])
        ax.set_xlabel("MPS Share of AI (%)", fontsize=13)
        ylabel(ax, "Rejected AI\nRequests (%)")
        style(ax, grid="both")
        save(fig, "eval_ai_share")
    base.legend("eval_ai_legend", list(AI_RATES.items()), width=10.6)


ICI = {   # bar label: (color, run structure)
    "Reverb, NRx Trained with Interference": REVERB,
    "Reverb, NRx Trained without Interference": "#f0a46b",
    "Conventional": CONV,
    "Reverb on MMSE-IRC": "#7a2f0c",
    "MMSE-IRC": "#9fa8b3",
}
SEL = {   # bars of Figure 18(c): one NRx for every slot (the colors of (a) and (b)), Receiver Selector, and the bound
    "Reverb, NRx Trained without Interference": ICI["Reverb, NRx Trained without Interference"],
    "Reverb, NRx Trained with Interference": ICI["Reverb, NRx Trained with Interference"],
    "Reverb, Receiver Selector": "#7e57c2",
    "Better NRx per TB": "white",
}
ICI_RUNS = {"Macro Cell": [("10 dB", "ici_uma_inr10"), ("20 dB,\n2 Users", "i1_uma_k2_inr20"), ("20 dB,\n4 Users", "i1_uma_k4_inr20")],
            "Small Cell": [("10 dB", "ici_umi_inr10"), ("20 dB,\n2 Users", "i1_umi_k2_inr20"), ("20 dB,\n4 Users", "i1_umi_k4_inr20")]}


def ici_values(run):
    """Retransmissions per 100 TBs of the five bars of a condition, None for a run that has not finished; the runs of the
    NRx trained with interference carry the same conventional and MMSE-IRC receivers."""
    trained, published = (os.path.join(RES, f"{run}{x}{base.SUFFIX}.json") for x in ("_iciaware", ""))
    t = json.load(open(trained))["all"] if os.path.exists(trained) else None
    p = json.load(open(published))["all"] if os.path.exists(published) else None
    ref = t or p
    if ref is None:
        return None
    val = lambda d, k: d[k]["resends_per_100"] if d and k in d else None
    return {"Reverb, NRx Trained with Interference": val(t, "ours"), "Reverb, NRx Trained without Interference": val(p, "ours"),
            "Conventional": val(ref, "ai_and_ran"), "Reverb on MMSE-IRC": val(t, "ours_irc"), "MMSE-IRC": val(ref, "ai_and_ran_irc")}


def interference():
    for (cell, conds), name in zip(ICI_RUNS.items(), ("eval_ici_macro", "eval_ici_small")):
        groups = [(g, ici_values(r)) for g, r in conds if ici_values(r) and ici_values(r)["Reverb, NRx Trained with Interference"]]
        fig, ax = plt.subplots(figsize=PANEL)
        n, width = len(ICI), 0.16
        top = 36
        for gi, (g, v) in enumerate(groups):
            for i, label in enumerate(ICI):
                if v[label] is None:
                    continue
                x = gi + (i - (n - 1) / 2) * width
                ax.bar(x, v[label], width=width * 0.92, color=ICI[label], zorder=3)
                ref = {"Conventional": "Reverb, NRx Trained with Interference", "MMSE-IRC": "Reverb on MMSE-IRC"}.get(label)
                if ref and v[ref]:
                    ax.text(x, v[label] + 0.6, f"{v[label] / v[ref]:.1f}×", ha="center", va="bottom", fontsize=VALUE - 3.5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g for g, _ in groups])
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylim(0, top)
        ylabel(ax, Y_RETX)
        ax.tick_params(axis="x", labelsize=10.5)
        style(ax)
        save(fig, name)
    # N19: cells whose interference changes between slots (interference in about three quarters of the slots, n19_*_mix,
    # or in a quarter, n19_*_mix75): one NRx for every slot, Receiver Selector, and the better NRx for each TB (a bound),
    # as multiples of the conventional retransmissions (src/analysis/selector.py)
    sel = [(f"{cell},\n{share}", os.path.join(RES, f"n19_{c}_selector{tag}{base.SUFFIX}.json"))
           for cell, c in (("Macro", "uma"), ("Small", "umi")) for share, tag in (("75%", ""), ("25%", "75"))]
    if all(os.path.exists(f) for _, f in sel):
        series = {k: [] for k in SEL}
        for _, f in sel:
            d = json.load(open(f))
            ch = d["choices"]
            for k, choice in zip(SEL, ("published", "trained", d["best_theta"], "oracle")):
                series[k].append(ch[choice]["retx_cut_x"])
        fig, ax = plt.subplots(figsize=PANEL)
        out = grouped(ax, [g for g, _ in sel], series, SEL, width=0.2)
        for b in out["Better NRx per TB"]:
            b.set_hatch("////"); b.set_edgecolor(base.BOUND); b.set_linewidth(0.8)
        for b in out["Reverb, Receiver Selector"]:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.1f}", ha="center", va="bottom",
                    fontsize=VALUE - 3.5)
        ax.set_ylim(0, 3)
        ax.set_yticks([0, 1, 2, 3])
        ylabel(ax, Y_REDUCTION)
        ax.set_xlabel("Slots with Interference", fontsize=11)
        ax.tick_params(axis="x", labelsize=9.5)
        style(ax)
        save(fig, "eval_ici_mixed")
    fig = plt.figure(figsize=(11.4, 1.05))     # three rows: the labels of (a), (b) and (c) do not fit in two
    labels = list(ICI) + ["Reverb, Receiver Selector", "Better NRx per TB"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ICI.values()]
    handles += [plt.Rectangle((0, 0), 1, 1, color=SEL["Reverb, Receiver Selector"]),
                plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=base.BOUND, hatch="////", linewidth=0.8)]
    fig.legend(handles, labels, loc="center", ncol=3, fontsize=LEGEND, borderpad=0.15, columnspacing=1.6,
               handlelength=1.3, frameon=False)
    for ext, kw in (("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
                    ("png", {"dpi": 220, "metadata": {"Software": None}})):
        fig.savefig(os.path.join(base.OUT, f"eval_ici_legend.{ext}"), **kw)
    plt.close(fig)
    print("wrote eval_ici_legend")


SENS_RX = {"K-Best, LMMSE Estimate": "#a39f8f", "K-Best, True Channel": "#8c897b"}


def sensitivity():
    """Retransmissions per 100 TBs with 273, 106 and 52 resource blocks (N3, N21), and the failed TBs of the LMMSE
    receiver that K-best detection decodes with the LMMSE estimate and with the true channel, by receive antennas and
    users (N5 with four seeds for 4 antennas and 2 users, U1 for the others)."""
    groups = [("273\nPRBs", ("n3_uma_v3_cb", "n3_uma_v3_more")), ("106\nPRBs", ("n21_uma_p106_v3",)), ("52\nPRBs", ("n21_uma_p52_v3",))]
    st = {g: {s: merged(existing(runs(*n)), k) for s, k in (("Reverb", "ours"), ("AI-for-RAN", "ai_for_ran"),
                                                         ("Conventional", "ai_and_ran"))} for g, n in groups}
    fig, ax = plt.subplots(figsize=PANEL)
    series = {s: [st[g][s]["resends_per_100"] for g, _ in groups] for s in SCHEME}
    bs = grouped(ax, [g for g, _ in groups], series, SCHEME)
    multiples(ax, bs, series["Reverb"], 36)
    ax.set_ylim(0, 36)
    ylabel(ax, Y_RETX)
    ax.tick_params(axis="x", labelsize=10.5)
    style(ax)
    save(fig, "eval_prb")
    conf = [("4 RX,\n2 Users", ("n5_uma_v3", "n5_uma_more1", "n5_uma_more2", "n5_uma_more3")), ("4 RX,\n4 Users", ("u1_uma_r4_u4",)),
            ("8 RX,\n4 Users", ("u1_uma_r8_u4_b1",)), ("16 RX,\n2 Users", ("u1_uma_r16_u2_b1",))]
    vals = {k: [] for k in SENS_RX}
    shown = []
    for g, names in conf:
        rs = [json.load(open(os.path.join(RES, f"{n}.json"))) for n in existing(runs(*names))]
        if not rs:
            continue
        w = np.array([r["fail_pct"]["baseline_lslin_lmmse"] * r["slots"] for r in rs])
        for label, key in zip(SENS_RX, ("baseline_lmmse_kbest", "baseline_perf_csi_kbest")):
            vals[label].append(float(np.dot(w, [r["recovers_pct_of_conventional_failures"][key] for r in rs]) / w.sum()))
        shown.append(g)
    fig, ax = plt.subplots(figsize=PANEL)
    bs = grouped(ax, shown, vals, SENS_RX, width=0.36)
    for label, bars in bs.items():
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.0f}", ha="center", va="bottom",
                    fontsize=VALUE - 3)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 50, 100])
    ylabel(ax, Y_DECODED)
    ax.tick_params(axis="x", labelsize=10.5)
    style(ax)
    save(fig, "eval_users")
    base.legend("eval_sens_legend", list(SCHEME.items()) + list(SENS_RX.items()), width=10.4)


def network():
    """Section 5.9, network settings (paper_numbers.sensitivity, docs/plan_setup_and_sensitivity.md): throughput under
    outer-loop link adaptation for each target block error rate (E5, results/n6_uma_v3h_q_f35_olla.json, MCS 5-16, mean and range
    over SNR 14-24 dB), the retransmission reduction of both rules at each Eb/No point of the macro traces against its
    first-transmission failure (E6, results/e2e3e6_timing_sweeps.json), and the late L1 results at each L1 deadline,
    the largest share over 4-24 cells of four GPUs (E4, results/e4_l1_deadline_recount.json)."""
    la = json.load(open(os.path.join(RES, f"n6_uma_v3h_q{base.SUFFIX}_olla.json")))
    res, snr = la["results"], sorted(la["points"])
    targets = ["0.01", "0.03", "0.05", "0.1", "0.2"]
    fig, ax = plt.subplots(figsize=PANEL4)
    xs = np.arange(len(targets))
    for label, key, dx in (("Reverb", "ours", -0.08), ("AI-for-RAN", "ai_for_ran", 0.08)):
        g = np.array([[res[f"snr{x:g}_target{t}"][key]["goodput_bits_per_tx"] / res[f"snr{x:g}_target{t}"]["ai_and_ran"]["goodput_bits_per_tx"]
                       for x in snr] for t in targets])
        m = g.mean(axis=1)
        ax.errorbar(xs + dx, m, yerr=[m - g.min(axis=1), g.max(axis=1) - m], color=SCHEME[label], linewidth=2.4, marker="o",
                    markersize=5, capsize=2.5, elinewidth=1.2, zorder=4 if label == "Reverb" else 3)
    ax.axhline(1, color=CONV, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{100 * float(t):g}" for t in targets])
    ax.set_ylim(0.9, 2.7)
    ax.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax.set_xlabel("Target (%)")
    ax.set_ylabel("Throughput (×)", fontsize=13)
    style(ax, grid="both")
    save(fig, "eval_net_target")

    ts = json.load(open(os.path.join(RES, "e2e3e6_timing_sweeps.json")))["e6_point"]
    pts = sorted(ts.values(), key=lambda r: r["first_fail_pct"])
    fig, ax = plt.subplots(figsize=PANEL4)
    for label, key in (("Reverb, Full Wait", "wait"), ("Reverb, Latency-Neutral", "select_cb5")):
        ax.plot([r["first_fail_pct"] for r in pts], [r[key]["cut"] for r in pts], color=WAITS[label], linewidth=2.4, marker="o", markersize=5)
    ax.set_xlim(9, 20)
    ax.set_xticks([10, 15, 20])
    ax.set_ylim(1, 3.2)
    ax.set_yticks([1, 2, 3])
    ax.set_xlabel("Failed First\nTransmissions (%)", fontsize=12.5, linespacing=1.0)
    ylabel(ax, Y_REDUCTION, 11.5)
    style(ax, grid="both")
    save(fig, "eval_net_ebno")

    e4 = json.load(open(os.path.join(RES, "e4_l1_deadline_recount.json")))
    th = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    fig, ax = plt.subplots(figsize=PANEL4)
    for label, key in (("Conventional", "none"), ("Two Recoveries per GPU", "two"), ("Reverb", "reverb")):
        y = [max(max(r[f"late_pct_{t:g}"] for r in e4[key].values()), 0.005) for t in th]
        ax.plot(th, y, color=SCHED[label], linewidth=2.6 if label == "Reverb" else 2.0, marker="o", markersize=5)
    ax.set_yscale("log")
    ax.set_ylim(0.005, 100)
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_xticks([2.5, 3.0, 4.0, 5.0])
    ax.set_xticklabels(["2.5", "3", "4", "5"])
    ax.set_xlim(2.35, 5.15)
    ax.set_xlabel("L1 Deadline (ms)")
    ylabel(ax, Y_LATE)
    style(ax, grid="both")
    save(fig, "eval_net_l1")
    base.legend("eval_net_legend", [("Reverb, Full Wait", WAITS["Reverb, Full Wait"]),
                                    ("Reverb, Latency-Neutral", WAITS["Reverb, Latency-Neutral"]),
                                    ("AI-for-RAN", SCHEME["AI-for-RAN"])], width=8.6)
    base.legend("eval_net_legend2", [("Two Recoveries per GPU", SCHED["Two Recoveries per GPU"]), ("Conventional", CONV)], width=6.4)


USER_COLORS = {"Three Users": "#86bfae", "Four Users": "#2e7d6b"}
CELL_SHADES = {"4 Cells": "#2f4b6e", "8 Cells": "#5f86b5", "12 Cells": "#a9c1de"}
TDD_COLORS = {"Reverb": REVERB, "Reverb Without Fallback": "#9a6fb0", "Conventional": CONV}
ITER_COLORS = {"Eight Iterations": "#6b4f2a", "Six Iterations": "#a87f4b", "Five Iterations": "#dbb98a"}


def iterations():
    """N35/N36 (results/n36/summary.json): the large NRx fine-tuned for four users with 4-8 iterations, three and four
    users per slot.  The recovery path in the runtime with one cell on one GPU (99th percentile) against the time from
    the L1 result to the recovery deadline (dashed, paper_numbers.Timing), the failed TBs of the conventional receiver
    that the NRx decodes on the 256 slots of each user count, and the failed TBs recovered on time with four users on
    four GPUs at 4, 8 and 12 cells (the rejection of each run assumes the path of its iterations)."""
    import paper_numbers as pn
    s = json.load(open(os.path.join(RES, "n36", "summary.json")))
    its = [4, 5, 6, 7, 8]
    fig, ax = plt.subplots(figsize=PANEL4)
    for label, n in (("Three Users", 3), ("Four Users", 4)):
        ax.plot(its, [s[f"u{n}_it{i}"]["path_p99_ms"] for i in its], color=USER_COLORS[label], linewidth=2.4,
                marker="o", markersize=5, zorder=3)
    ax.axhline(pn.Timing.deadline - pn.Timing.l1, color=CONV, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
    ax.set_xticks(its)
    ax.set_ylim(4, 12)
    ax.set_yticks([4, 8, 12])
    ax.set_xlabel("Iterations")
    ylabel(ax, "Recovery\nPath (ms)")
    style(ax, grid="both")
    save(fig, "eval_iter_path")
    fig, ax = plt.subplots(figsize=PANEL4)
    for label, n in (("Three Users", 3), ("Four Users", 4)):
        ax.plot(its, [s[f"u{n}_it{i}"]["rescued_pct"] for i in its], color=USER_COLORS[label], linewidth=2.4,
                marker="o", markersize=5)
    ax.set_xticks(its)
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 25, 50])
    ax.set_xlabel("Iterations")
    ylabel(ax, Y_DECODED)
    style(ax, grid="both")
    save(fig, "eval_iter_decoded")
    fig, ax = plt.subplots(figsize=PANEL4)
    for label, c in (("4 Cells", "4"), ("8 Cells", "8"), ("12 Cells", "12")):
        ax.plot(its, [s[f"u4_it{i}"]["load"][c]["recovered_pct"] for i in its], color=CELL_SHADES[label], linewidth=2.4,
                marker="o", markersize=5)
    ax.set_xticks(its)
    ax.set_ylim(0, 6)
    ax.set_yticks([0, 3, 6])
    ax.set_xlabel("Iterations")
    ylabel(ax, Y_RECOVERED)
    style(ax, grid="both")
    save(fig, "eval_iter_server")
    base.legend("eval_iter_legend", list(USER_COLORS.items()) + list(CELL_SHADES.items()), width=10.0)
    # DDSUU (N31/N34/N37, results/n37/summary.json): late L1 results on four GPUs by cells, mean over the seeds of each
    # density; Reverb with the fallback of Section 4.3 (lower priority on the SMs the L1 leaves with one cell per GPU, no
    # recovery with more), Reverb at the same priority as the L1, and no recovery
    t = json.load(open(os.path.join(RES, "n37", "summary.json")))
    cells = ["4", "8", "12"]
    late = lambda k, c: 100.0 - float(np.mean([r["l1_on_time_pct"] for r in t[k][c].values()]))
    series = {"Reverb": [late("low_priority_slice" if c == "4" else "l1_only", c) for c in cells],
              "Reverb Without Fallback": [late("same_priority", c) for c in cells],
              "Conventional": [late("l1_only", c) for c in cells]}
    fig, ax = plt.subplots(figsize=PANEL4)
    grouped(ax, cells, series, TDD_COLORS, width=0.26)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 100)
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_xlabel("Cells per Server")
    ylabel(ax, Y_LATE)
    style(ax)
    save(fig, "eval_iter_tdd")
    base.legend("eval_iter_legend2", list(TDD_COLORS.items()), width=8.6)
    # two users on the server of Figure 14 with 6 and 5 iterations (N38, results/n38/summary.json): failed TBs recovered
    # on time by cells as a multiple of eight iterations (dashed), mean over seeds 1-3, each count with its own bound
    t2 = json.load(open(os.path.join(RES, "n38", "summary.json")))
    cells2 = [4, 8, 12, 16, 20, 24]
    fig, ax = plt.subplots(figsize=PANEL4)
    base8 = [t2["8"]["load"][str(c)]["recovered_pct"] for c in cells2]
    for label, it in (("Six Iterations", "6"), ("Five Iterations", "5")):
        ax.plot(cells2, [t2[it]["load"][str(c)]["recovered_pct"] / b for c, b in zip(cells2, base8)],
                color=ITER_COLORS[label], linewidth=2.4, marker="o", markersize=5, zorder=3)
    ax.axhline(1, color=ITER_COLORS["Eight Iterations"], linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
    ax.set_xticks([4, 8, 12, 16, 20, 24])
    ax.set_ylim(0.8, 1.3)
    ax.set_yticks([0.8, 1.0, 1.2])
    ax.set_xlabel("Cells per Server")
    ylabel(ax, "Failed TBs\nRecovered (\u00d7)")
    style(ax, grid="both")
    save(fig, "eval_iter_two")
    base.legend("eval_iter_legend3", list(ITER_COLORS.items()), width=8.0)


if __name__ == "__main__":
    os.chdir(base.ROOT)      # paper_numbers.py reads results/ and src/sim relative to the repository root
    effect()
    delay()
    pairing()
    gpu()
    ai()
    interference()
    sensitivity()
    receivers()
    network()
    iterations()

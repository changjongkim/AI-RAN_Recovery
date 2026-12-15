#!/usr/bin/env python3
"""Event simulation of the closed-loop runtime (src/runtime/harq/harq_rt.py): the same rules and decode tables, with the L1 and
the recovery path as fixed times instead of GPU runs.  It checks the real-time runs (same counts where the GPUs keep the times)
and screens scheduler settings before a GPU run.
usage: harq_sim.py --set macro --cells 4,8,16 --schemes conventional,full,select --engine it8 [--order value|latest] [--rows 0:8192]"""
import argparse
import json
from pathlib import Path

import numpy as np

REC = Path(__file__).resolve().parents[2]
PATH = {"it8": (6.1, 6.6, 4.75), "it6": (5.0, 5.5, 3.65), "it5": (4.6, 5.1, 3.2)}     # recovery path, path + guard, inference (ms)


class Table:
    def __init__(self, name, engine, mcs=(14,)):
        self.z = []
        for m in mcs:
            d = np.load(REC / "data/e1" / name / f"table_m{m}.npz")
            z = {"l1": [d["conv_t0"]] + [d[f"sep_c{t}"] for t in (1, 2, 3)], "ai": [d[f"small_c{t}"] for t in range(4)],
                 "cb": [d["cbfail_t0"]] + [d[f"cbfail_c{t}"] for t in (1, 2, 3)],
                 "rec": [[d[f"rec_{engine}_t{t}_h{h}"] for h in range(1 << t)] for t in range(4)]}
            z = {k: ([[x.tolist() for x in y] for y in v] if k == "rec" else [x.tolist() for x in v]) for k, v in z.items()}
            z["blocks"] = int(d["cbfail_t0"].max())
            self.z.append(z)
            self.point = d["point"]


def simulate(tab, cells, gpus=4, periods=4000, scheme="reverb", gate="full", k=5, parallel=True, engine="it8", order="value", value=None,
             reject=True, rows=None, seed=1, lead=3.5, l1_ms=1.4, l1_jitter=0.15, margin=0.15, warmup=100, la=None, sizes=None, point=None,
             path=None, bound=None, service=None):
    z = tab.z
    path = path or PATH[engine][0]
    bound = bound or PATH[engine][1]
    service = service or PATH[engine][2]         # the GPU accepts the next slot when the inference ends (pipeline)
    D = 14.5 - lead
    slack = D - bound
    all_rows = np.arange(len(tab.point))
    if rows:
        all_rows = all_rows[rows[0]:rows[1]]
    if point is not None:
        all_rows = all_rows[np.isclose(tab.point[all_rows], point)]
    orders = []
    for c in range(cells):
        r = np.random.default_rng([seed, c])
        orders.append(np.concatenate([r.permutation(all_rows) for _ in range(periods // len(all_rows) + 1)])[:periods].tolist())
    jit = np.random.default_rng(seed + 77)
    free_at = [0.0] * gpus
    queue = []                      # [prio, order, latest, cell, period]
    status = {}                     # (cell, period) -> ("run", done) | ("rejected", time)
    open_tbs = [[] for _ in range(cells)]
    log = []
    ptr = [[la["start"]] * 2 for _ in range(cells)] if la else None
    if la:
        up, down = la["down"] * la["target"] / (1 - la["target"]), la["down"]
        M = len(z)
    runs = 0

    def dispatch(now):
        """Run the queue on the GPUs up to time now."""
        nonlocal runs
        while queue:
            g = min(range(gpus), key=lambda i: free_at[i])
            t = max(free_at[g], min(q[5] for q in queue))
            if t >= now:
                return
            ready = [q for q in queue if q[5] <= t]
            if reject:
                for q in [q for q in ready if q[2] < t]:
                    status[(q[3], q[4])] = ("rejected", max(q[2], q[5]))
                    queue.remove(q); ready.remove(q)
                if not ready:
                    continue
            q = min(ready)
            queue.remove(q)
            status[(q[3], q[4])] = ("run", t + path)
            free_at[g] = t + service
            runs += 1

    def predicted(o, latest, t):
        at = sorted(max(t, f) for f in free_at)
        for q in sorted(queue):
            if q[0] or (q[1], q[2]) > (o, latest):
                break
            if at[0] > q[2]:
                continue
            at[0] += service; at.sort()
        return at[0]

    def outcome(tb, t):
        h = 0
        for j in range(t):
            s = status.get((tb["c"], tb["q"][j]))
            if s and s[0] == "run":
                h |= 1 << j
        return z[tb["m"]]["rec"][t][h][tb["row"]][tb["u"]]

    l1tab = "ai" if scheme == "ai_for_ran" else "l1"
    for p in range(periods):
        rel = 2.5 * p
        dispatch(rel)
        cut = rel - lead - 0.5
        arrivals = []
        for c in range(cells):
            still = []
            for tb in open_tbs[c]:
                for t in list(tb["open"]):
                    s = status.get((c, tb["q"][t]))
                    rt = 2.5 * tb["q"][t]
                    if s and s[0] == "run" and s[1] <= rel:
                        tb["open"].remove(t)
                        good = outcome(tb, t)
                        if good and (tb["d"] is None or s[1] < tb["d"]):
                            tb["d"] = s[1]
                        if t == tb["t"] and tb["g"] is None and (not good or s[1] > rt + D):
                            tb["g"] = min(s[1], rt + D)
                    elif s and s[0] == "rejected" and s[1] <= rel:
                        tb["open"].remove(t)
                        if t == tb["t"] and tb["g"] is None:
                            tb["g"] = s[1]
                    elif t == tb["t"] and tb["g"] is None and rel >= rt + D:
                        tb["g"] = rt + D
                if la and not tb["learn"]:
                    if tb["d"] is not None and tb["g"] is None and tb["d"] <= cut:
                        ptr[c][tb["u"]] += up; tb["learn"] = True
                    elif tb["g"] is not None and tb["g"] <= cut and tb["t"] == 0:
                        ptr[c][tb["u"]] -= down; tb["learn"] = True
                if tb["g"] is None and tb["d"] is not None and (tb["learn"] or not la):
                    log.append(tb); continue
                if tb["g"] is not None and tb["t"] == 3 and (tb["d"] is not None or not tb["open"]):
                    log.append(tb); continue
                still.append(tb)
            open_tbs[c] = still
            if la:
                ptr[c] = [min(M - 1 + 0.49, max(-0.49, x)) for x in ptr[c]]
            send = []
            for u in (0, 1):
                best = None
                for tb in still:
                    if tb["u"] == u and tb["g"] is not None and tb["g"] <= cut and tb["t"] < 3 and (best is None or tb["g"] < best["g"]):
                        best = tb
                if best is None:
                    best = {"c": c, "row": orders[c][p], "u": u, "m": int(round(ptr[c][u])) if la else 0, "t": 0, "q": [p], "g": None, "d": None,
                            "open": [], "learn": False, "f": False, "wait": False}
                    open_tbs[c].append(best)
                else:
                    best["t"] += 1; best["q"].append(p); best["g"] = None
                send.append(best)
            done = rel + l1_ms + abs(jit.normal(0, l1_jitter))
            ok = [z[b["m"]][l1tab][b["t"]][b["row"]][b["u"]] for b in send]
            pair = send[0]["row"] == send[1]["row"] and send[0]["t"] == send[1]["t"] and send[0]["m"] == send[1]["m"]
            waiting = fails = 0
            v = 0.0
            for u, tb in enumerate(send):
                if tb["d"] is not None:
                    open_tbs[c].remove(tb); log.append(tb); continue
                if ok[u]:
                    tb["d"] = done
                    if not la or tb["learn"]:
                        open_tbs[c].remove(tb); log.append(tb)
                    continue
                cb = z[tb["m"]]["cb"][tb["t"]][tb["row"]][u]
                if tb["t"] == 0:
                    tb["f"] = True
                fails += 1
                tb["wait"] = scheme == "reverb" and (gate == "full" or tb["t"] > 0 or 0 <= cb <= k)
                waiting += tb["wait"]
                if value:
                    kind = 0 if tb["t"] == 0 else 1 if all(status.get((c, q), ("", 0))[0] == "run" for q in tb["q"][:-1]) else 2
                    v += value[kind][int(cb >= z[tb["m"]]["blocks"])][(0 if ok[1 - u] else 1) if pair else 2]
                if not tb["wait"]:
                    tb["g"] = done
                if tb["wait"] or (scheme == "reverb" and parallel):
                    tb["open"].append(tb["t"])
            if fails and scheme == "reverb" and (waiting or parallel):
                arrivals.append((done, c, 0 if waiting else 1, -v if order == "value" else 0.0))
        for done, c, prio, o in sorted(arrivals):
            dispatch(done)
            latest = rel + slack
            if prio == 0 and reject and predicted(o, latest, done) > latest + margin:
                status[(c, p)] = ("rejected", done)
                continue
            queue.append([prio, o, latest, c, p, done])
    sel = [tb for tb in log if warmup <= tb["q"][0] < periods - 24]
    n = len(sel)
    tx = np.array([tb["t"] + 1 for tb in sel])
    dl = np.array([np.inf if tb["d"] is None else tb["d"] - 2.5 * tb["q"][0] for tb in sel])
    fail = np.array([tb["f"] for tb in sel])
    out = {"tbs": n, "first_fail_pct": 100 * fail.mean(), "retx_per_100": 100 * (tx - 1).mean(), "lost_pct": 100 * np.isinf(dl).mean(), "runs": runs,
           "busy_pct": 100 * runs * service / (gpus * 2.5 * periods), "delivery": np.sort(dl[fail])}
    if sizes:
        m = np.array([tb["m"] for tb in sel])
        out["goodput"] = float((np.asarray(sizes)[m] * np.isfinite(dl)).sum() / tx.sum())
        out["mcs"] = float(m.mean())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="macro")
    p.add_argument("--cells", default="4,8,12,16,20,24")
    p.add_argument("--schemes", default="conventional,full,select")
    p.add_argument("--engines", default="it8,it6,it5")
    p.add_argument("--orders", default="value,latest")
    p.add_argument("--gpus", type=int, default=4)
    p.add_argument("--periods", type=int, default=2000)
    p.add_argument("--seeds", default="1")
    p.add_argument("--rows", default="")
    a = p.parse_args()
    v = json.loads((REC / "results/e1" / f"value_{a.set}.json").read_text())
    rows = [int(x) for x in a.rows.split(":")] if a.rows else v["evaluation_rows"]
    tabs = {e: Table(a.set, e) for e in a.engines.split(",")}
    for c in [int(x) for x in a.cells.split(",")]:
        base = None
        for s in a.schemes.split(","):
            for e in (a.engines.split(",") if s in ("full", "select") else [a.engines.split(",")[0]]):
                for o in (a.orders.split(",") if s in ("full", "select") else ["latest"]):
                    r = [simulate(tabs[e], c, a.gpus, a.periods, "reverb" if s in ("full", "select") else s, s if s in ("full", "select") else "full", engine=e,
                                  order=o, value=v["value"], rows=rows, seed=int(q)) for q in a.seeds.split(",")]
                    x = float(np.mean([y["retx_per_100"] for y in r])); lost = float(np.mean([y["lost_pct"] for y in r]))
                    base = base or x
                    print(f"{c:2d} cells {s:12s} {e} {o:6s} retx {x:5.2f} ({base / x:.2f}x) lost {lost:.2f}% busy {np.mean([y['busy_pct'] for y in r]):.0f}%", flush=True)

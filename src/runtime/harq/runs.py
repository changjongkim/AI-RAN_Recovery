#!/usr/bin/env python3
"""Runs of the closed-loop runtime from a list of settings; a run whose output exists is skipped.
usage (on a node): runs.py --set macro --schemes conventional,full,select,ai_for_ran --cells 4,8,16 --seeds 1,2
       [--engine it8|it6|it5|auto] [--periods 4000] [--mcs 10,...,16 --snr 6,8,10,12,14,16 --target 0.1] [--tag TEXT]
       [--opt key=value ...]
       --engine auto: the iteration count of results/e1/profile.json for the GPUs and cells (chosen on the profiling seed)
output: results/e1/<name>.json and <name>_work/records.npz"""
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REC = Path(__file__).resolve().parents[3]
RT = "/softwall_runtime/engines/nv"
INFERENCE = {"8": 4.6, "6": 3.6, "5": 3.05, "t": 1.3}        # "t": the real-time NRx (rt) as the recovery receiver        # ms, the start value of the running mean of the controller
ENGINES = {   # engine, median path (ms), latest-start bound (99th percentile, one cell on one GPU, + 0.9 ms): N38
    "it8": (f"{RT}/nrx_large_273prb_2ue.trt", 6.0, 6.8),
    "it6": (f"{REC}/src/engines/n38/nrx_large_273prb_2ue_it6.trt", 4.7, 5.7),
    "it5": (f"{REC}/src/engines/n38/nrx_large_273prb_2ue_it5.trt", 4.2, 5.2),
    "rt": (f"{RT}/nrx_rt_273prb_2ue.trt", 2.7, 3.6)}     # review of Reverb (6): the real-time NRx as the recovery receiver (start values; the controller measures)
for k, base in (("8", "it8"), ("6", "it6"), ("5", "it5")):      # E6: the published NRx, the one trained with interference, and Receiver Selector
    ici = f"{REC}/src/engines/nrx_large_ici_273prb_2ue.trt" if k == "8" else f"{REC}/src/engines/e6/nrx_large_ici_273prb_2ue_it{k}.trt"
    ENGINES["pub" + k] = ENGINES[base]
    ENGINES["ici" + k] = (ici,) + ENGINES[base][1:]
    ENGINES["sel" + k] = (ENGINES[base][0],) + ENGINES[base][1:] + (ici,)
USERS4 = {    # E4: cells with four users, the NRx fine-tuned for one to four users (exp/n36_iter_engines.sh); start values as above
    f"it{k}": (f"{REC}/src/engines/n36/nrx_large_mu4_273prb_4ue_it{k}.trt", med, bound) for k, med, bound in ((6, 8.6, 10.0), (5, 7.6, 8.8), (4, 6.6, 7.9))}
p = argparse.ArgumentParser()
p.add_argument("--set", default="macro")
p.add_argument("--schemes", default="conventional,full,select,ai_for_ran")
p.add_argument("--cells", default="4,8,12,16,20,24")
p.add_argument("--seeds", default="1")
p.add_argument("--engine", default="it8")
p.add_argument("--gpus", type=int, default=4)
p.add_argument("--periods", type=int, default=4000)
p.add_argument("--ring", type=int, default=256)
p.add_argument("--mcs", default="14")
p.add_argument("--snr", default="")
p.add_argument("--target", type=float, default=0.1)
p.add_argument("--start", type=float, default=3.0)
p.add_argument("--warmup", type=int, default=0)
p.add_argument("--lead", type=float, default=3.5)
p.add_argument("--ur", type=float, default=14.5, help="start of the last uplink slot U_r to which a recovery can move the retransmission (ms); D = U_r - L")
p.add_argument("--order", default="value", help="value: the slots with the most expected recovered TBs first; latest: the latest start first")
p.add_argument("--mixed", default="", help="engine of every second cell, e.g. it5 (a server whose recoveries have two run times)")
p.add_argument("--rows", default="", help="FIRST:LAST slots of the table (default: those of results/e1/value_<set>.json)")
p.add_argument("--variant", default="", help="a scheduler of Figure 13: noreject, two (recoveries per GPU), four, arrival, arrival_noreject, "
                                                  "latereject (only at the latest start), local (a fixed GPU per cell)")
p.add_argument("--users", type=int, default=2, choices=[2, 4])
p.add_argument("--ls-factor", default="", help="with --users 4: the factor of the channel estimate (src/runtime/users/ls_factor.py)")
p.add_argument("--tag", default="")
p.add_argument("--opt", nargs="*", default=[])
p.add_argument("--own-values", action="store_true")
p.add_argument("--values", default="", help="suffix of another table, e.g. nocb: without the code-block results of the L1")
p.add_argument("--dry", action="store_true")
p.add_argument("--activity", default="", help="P:MODE:RUN, partial load of every cell, e.g. 0.5:bursty:8 (idle periods without new TBs)")
a = p.parse_args()
USER_TAG = a.tag                                     # --tag, kept behind the name of the order
out = REC / "results/e1"
(out / "configs").mkdir(parents=True, exist_ok=True)
data = REC / "data/e1" / a.set
mcs = a.mcs.split(",")
env = None
if a.mixed or a.order in ("deadline", "arrival", "rate") or "granted" in a.schemes or "spread" in a.variant:      # the general version of the runtime
    env = {**os.environ, "HARQ_RT": "harq_rt_mu.py"}
if a.users == 4:
    assert len(mcs) == 1 and a.ls_factor
    ENGINES = USERS4
    INFERENCE = {"6": 6.7, "5": 5.7, "4": 4.7}
    env = {**os.environ, "HARQ_RT": "harq_rt_mu.py", "REC_USERS_MCS": mcs[0], "REC_LS_FACTOR": str(Path(a.ls_factor).resolve())}


ACT = f"a{round(100 * float(a.activity.split(':')[0]))}{a.activity.split(':')[1][0]}" if a.activity else ""
UTAG = f"U{a.ur:g}" if a.ur != 14.5 else ""
PTAG = "_".join(x for x in (UTAG, ACT) if x)     # the profile of a server with another deadline or load


def config(scheme, cells, seed, snr):
    eng = a.engine
    if eng == "auto":
        eng = "it8"
        if scheme in ("full", "select", "granted"):
            own = out / (f"profile_{a.set}_{PTAG}.json" if PTAG else f"profile_{a.set}.json")
            eng = json.loads((own if own.exists() else out / "profile.json").read_text())[f"g{a.gpus}"][str(cells)]
    if a.users == 4 and eng not in ENGINES:            # the schemes without a recovery only need a table that exists
        eng = next(iter(ENGINES))
    if scheme not in ("full", "select", "granted") and a.users != 4:      # a scheme without a recovery only needs columns that exist
        with zipfile.ZipFile(data / f"table_m{mcs[0]}.npz") as z:
            names = set(z.namelist())
        if f"rec_{eng}_t0_h0.npy" not in names:
            eng = next(e for e in ENGINES if f"rec_{e}_t0_h0.npy" in names)
    path, med, bound = ENGINES[eng][:3]
    kind = "reverb" if scheme in ("full", "select", "granted") else scheme        # granted: every grant at the L1 result, the recoveries still run
    cfg = {"cells": cells, "gpus": a.gpus, "cell_gpu": [c % a.gpus for c in range(cells)], "lanes": a.gpus,
           "lane_gpu": list(range(a.gpus)), "periods": a.periods, "period_ms": 2.5, "warmup": a.warmup or (800 if a.snr else 100),
           "scheme": kind, "gate": {"select": "select", "granted": "never"}.get(scheme, "full"), "k": 5, "parallel": 1,
           "engine": path, "engine_name": eng, "small_engine": f"{RT}/nrx_rt_273prb_2ue.trt",
           "deadline_ms": a.ur - a.lead, "lead_ms": a.lead, "l1_deadline_ms": 4.0, "path_ms": med, "bound_ms": bound, "margin_ms": 0.15,
           "profiles": [f"nv_mu2_m{m}" for m in mcs], "ring": a.ring, "datasets": [str(data / f"t{t}") for t in range(4)],
           "tables": [[str(data / f"table_m{m}.npz")] for m in mcs], "seed": seed}
    if a.users == 4:
        cfg["users"], cfg["profiles"] = 4, ["nv_mu4"]
    split = out / f"value_{a.set}.json"
    if split.exists():
        v = json.loads(split.read_text())
        cfg["rows"], cfg["value"] = v["evaluation_rows"], v["value"]
    if a.own_values and eng != "it8":                  # the table of the iteration count of the server instead of the one of eight iterations
        cfg["value"] = json.loads((out / f"value_{a.set}_{eng}.json").read_text())["value"]
    if a.values:                                       # another table of the expected decoded TBs, results/e1/value_<set>_<values>.json
        cfg["value"] = json.loads((out / f"value_{a.set}_{a.values}.json").read_text())["value"]
    if a.rows:
        cfg["rows"] = [int(x) for x in a.rows.split(":")]
    cfg["order"] = a.order
    if eng.startswith("sel") and kind == "reverb":
        cfg["engine_interference"], cfg["use_key"] = ENGINES[eng][3], f"use_ici{eng[3:]}"
    if a.snr:
        cfg["point"] = float(snr)
        cfg["la"] = {"target": a.target, "down": 0.25, "start": a.start}
    if kind == "reverb" and not a.variant.startswith(("two", "four", "nopipe")):     # two recovery processes per GPU, one inference at a time
        cfg["pipeline"], cfg["inference_ms"] = 1, INFERENCE[eng[-1]]
        cfg["lanes"], cfg["lane_gpu"] = 2 * a.gpus, [g for g in range(a.gpus) for _ in range(2)]
    if a.mixed and kind == "reverb":
        other = ENGINES[a.mixed]
        cfg.update({"cell_class": [(c // a.gpus) % 2 if cells > a.gpus else c % 2 for c in range(cells)], "engine_interference": other[0],
                    "engine_name_b": a.mixed, "value_b": json.loads((out / f"value_{a.set}_{a.mixed}.json").read_text())["value"], "path_b_ms": other[1], "inference_b_ms": INFERENCE[a.mixed[-1]]})
    if a.variant:
        assert kind == "reverb"
        if "noreject" in a.variant:
            cfg["reject"] = 0
        if a.variant.startswith(("two", "four")):
            n = 2 if a.variant.startswith("two") else 4
            if "fixed" in a.variant:
                cfg["adapt"] = 0                       # the admission uses the run time of one recovery alone
            cfg["lanes"], cfg["lane_gpu"] = n * a.gpus, [g for g in range(a.gpus) for _ in range(n)]
        if a.variant == "latereject":
            cfg["reject_at"] = "latest_start"
        if a.variant == "rejectd0":
            cfg["reject_at"] = "d0"                    # review of Reverb (7): the prediction at D0 instead of the L1 result
        if a.variant == "local":
            cfg["local"] = 1
        if "spread" in a.variant:
            cfg["spread"] = 1                          # synthetic control: the slots of the cells do not arrive at the same time
        if a.variant.startswith("arrival"):
            cfg["start"] = "arrival"
    if scheme == "select":                         # the order counts only the waiting TBs (with Full Wait every failed TB waits)
        cfg["value_waiting"] = 1
    if a.activity:
        q, mode, run = a.activity.split(":")
        cfg["activity"] = {"p": float(q), "mode": mode, "run": float(run)}
    for o in a.opt:
        k, v = o.split("=")
        cfg[k] = json.loads(v)
    name = f"{a.set}_{scheme}"
    if kind == "reverb":
        name += f"_{eng}"
    name += f"_g{a.gpus}c{cells}"
    if a.snr:
        name += f"_snr{snr}t{a.target:g}"
    if a.lead != 3.5:
        name += f"_L{a.lead:g}"
    if UTAG:
        name += f"_{UTAG}"
    if kind == "reverb" and a.order != "value":
        a.tag = ("fifo" if a.order == "arrival" else a.order) + USER_TAG          # "arrival" alone is the variant that starts before the CRC
    if a.mixed and kind == "reverb":
        a.tag = f"mix{a.mixed}" + (a.order if a.order != "value" else "")
    if a.variant or a.tag:
        name += f"_{a.variant}{a.tag}"
    if ACT:
        name += f"_{ACT}"
    return name + f"_s{seed}", cfg


todo = [config(s, int(c), int(seed), q) for seed in a.seeds.split(",") for c in a.cells.split(",")
        for q in (a.snr.split(",") if a.snr else [""]) for s in a.schemes.split(",")]
fail = 0
for name, cfg in todo:
    res, work = out / f"{name}.json", out / f"{name}_work"
    if res.exists():
        continue
    if a.dry:
        print(name)
        continue
    c = out / "configs" / f"{name}.json"
    c.write_text(json.dumps(cfg, indent=1))
    t0 = time.time()
    r = subprocess.run(["bash", str(Path(__file__).resolve().with_name("run.sh")), str(c), str(res)], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True, env=env)
    if r.returncode or not res.exists():
        fail += 1
        print(f"FAILED {name}: {r.stdout[-1500:]}", flush=True)
        for f in sorted(work.glob("*.log")):
            t = f.read_text()
            if "Error" in t or "Traceback" in t:
                print(f.name, t[-900:], flush=True)
                break
        continue
    s = json.loads(res.read_text())["summary"]
    for f in list(work.glob("cell*.npz")) + list(work.glob("lane[0-9]*.npy")) + list(work.glob("*.ipc")):
        f.unlink()
    line = (f"{name}: fail {s['first_fail_pct']:.1f}% retx {s['retx_per_100']:.2f} lost {s['lost_pct']:.2f}% goodput "
            f"{s['goodput_bits_per_slot']:.0f} late {s['l1_late_pct']:.3f}% L1 {s['l1_ms'][0]:.2f}/{s['l1_ms'][2]:.2f} ms "
            f"agree {s['agree'][1]}/{s['agree'][0]}")
    if "recovery_runs" in s:
        k = s["controller"]
        line += (f" runs {s['recovery_runs']} path {s['recovery_ms'][0]:.2f} result {s['result_ms'][0]:.1f}/{s['result_ms'][2]:.1f} ms "
                 f"rejected {k['rejected_at_l1']}+{k['rejected_at_latest']} recovered {s['recovered_pct']:.1f}% busy {s['gpu_busy_pct']:.0f}%")
    print(f"{line} [{time.time() - t0:.0f} s]", flush=True)
sys.exit(1 if fail else 0)

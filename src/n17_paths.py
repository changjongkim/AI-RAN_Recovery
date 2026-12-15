#!/usr/bin/env python3
"""N17: how many whole receiver paths one A100 completes per second, on the UMa slots of N16 (two users, MCS 14,
273 PRBs, 4 RX), LDPC 20 iterations everywhere.
  small  LS estimate + small (real-time) neural receiver + LDPC + CRC: the Layer 1 of the AI-for-RAN structure, where
         the small model replaces cuPHY's channel estimate, equalizer and demapper for every block
  large  the same with the large neural receiver: the recovery path
  conv   cuPHY PUSCH (the conventional Layer 1)
For K = 1, 2, 4 threads, each with its own CUDA stream and path object, the paths run back to back for --seconds.
A cell needs its Layer 1 on every uplink slot (400 per second, DDDSU), so for the AI-for-RAN structure
cells per GPU <= small runs per second / 400; the recovery path serves (large runs per second) / (400 x share of slots
with a failure).  N13 measured the engines alone; this adds the LS estimate, LDPC and CRC and the real slots.
usage: GPU=0 rx python3 /rec/n17_paths.py --dataset DIR --small ENGINE --large ENGINE --output OUT.json
"""
import argparse
import json
import threading
import time
from pathlib import Path

import cupy as cp
import numpy as np

from cell_ring import CellRing
from slot_radio import conv_path, nrx_path

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", type=Path, required=True)
ap.add_argument("--profile", default="nv_mu2")
ap.add_argument("--small", required=True)
ap.add_argument("--large", required=True)
ap.add_argument("--kinds", default="small,large,conv")
ap.add_argument("--threads", default="1,2,4")
ap.add_argument("--seconds", type=float, default=15.0)
ap.add_argument("--count", type=int, default=256)
ap.add_argument("--start-at", type=float, default=0.0,
                help="unix time to start measuring after the warm-up (several processes under MPS measure together)")
ap.add_argument("--output", type=Path, required=True)
a = ap.parse_args()

total = json.loads((a.dataset / f"{a.profile}_meta.json").read_text())["count"]
ring = CellRing(a.dataset, a.profile, min(a.count, total), 0)
count = ring.ring


def make(kind, stream):
    if kind == "conv":
        return conv_path(ring.profile, ring.tb_bytes, stream, 20)
    return nrx_path({"engine": a.small if kind == "small" else a.large, "nrx_ldpc_iterations": 20},
                    ring.profile, ring.tb_bytes, stream)


report = {"dataset": str(a.dataset), "slots": count, "small": a.small, "large": a.large, "seconds": a.seconds, "runs": {}}
for kind in a.kinds.split(","):
    for k in (int(v) for v in a.threads.split(",")):
        name = f"{kind}_k{k}"
        try:
            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(k)]
            paths = [make(kind, s) for s in streams]
            for p in paths:                                   # warm-up (CUDA graphs, workspaces)
                for i in range(5):
                    p.run(ring.views[i], ring.slots[i])
            counts, lat, errors = [0] * k, [[] for _ in range(k)], []
            if a.start_at:
                time.sleep(max(0.0, a.start_at - time.time()))
            stop = time.perf_counter() + a.seconds

            def work(j):
                cp.cuda.Device(0).use()
                i = 37 * j
                try:
                    while time.perf_counter() < stop:
                        t = time.perf_counter()
                        paths[j].run(ring.views[i % count], ring.slots[i % count])
                        lat[j].append(time.perf_counter() - t)
                        counts[j] += 1
                        i += 1
                except Exception as e:                        # noqa: BLE001  recorded, the other runs go on
                    errors.append(repr(e))

            threads = [threading.Thread(target=work, args=(j,)) for j in range(k)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            ms = np.concatenate([np.asarray(x) for x in lat]) * 1e3 if any(lat) else np.zeros(1)
            rate = sum(counts) / a.seconds
            report["runs"][name] = {"kind": kind, "threads": k, "runs_per_s": rate, "ms_p50": float(np.percentile(ms, 50)),
                                    "ms_p99": float(np.percentile(ms, 99)), "cells_every_slot": rate / 400.0,
                                    "errors": errors[:3]}
            del paths
        except Exception as e:                                # noqa: BLE001
            report["runs"][name] = {"kind": kind, "threads": k, "error": repr(e)}
        print(name, json.dumps(report["runs"][name]), flush=True)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=1))

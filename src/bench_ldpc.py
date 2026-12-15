#!/usr/bin/env python3
"""GPU time of LDPC decoding (cuPHY) of the two TBs of one slot with 20 and 50 iterations, on the rate-recovered LLRs of the L1
(Section 3.1: more LDPC iterations as the recovery).  One slot of the rings of the closed-loop runs.
usage (container, rx of env.sh): bench_ldpc.py --root DATASET_DIR --engine ENGINE --output OUT.json"""
import argparse
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np

from cell_ring import CellRing
from decode_harq import Combiner
from probe_ldpc import SeparableConv
from slot_radio import nrx_path

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, required=True); p.add_argument("--profile", default="nv_mu2_m14")
p.add_argument("--engine", required=True); p.add_argument("--n", type=int, default=300); p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
ring = CellRing(a.root, a.profile, 16, 0)
stream = cp.cuda.Stream(non_blocking=True)
sep = SeparableConv(ring.profile, ring.tb_bytes, stream, 20)
base = nrx_path({"engine": a.engine, "nrx_ldpc_iterations": 20}, ring.profile, ring.tb_bytes, stream)
out = {}
for it in (20, 50):
    comb = Combiner(base, sep, it)
    t = []
    for i in range(a.n + 30):
        k = i % 16
        view, slot = ring.views[k], ring.slots[k]
        with stream:
            est = sep.estimator.estimate(rx_slot=view, slot=slot, pusch_configs=sep.configs)
            lw, nv = sep.noise.estimate(rx_slot=view, channel_est=est, slot=slot, pusch_configs=sep.configs)
            llr = [cp.array(x, copy=True) for x in sep.equalizer.equalize(rx_slot=view, channel_est=est, lw_inv=lw, noise_var_pre_eq=nv, pusch_configs=sep.configs)[0]]
        stream.synchronize()
        soft = comb.derate_sep(llr, 0)
        stream.synchronize()
        s = time.perf_counter_ns()
        comb.decode(soft, 0, ring.blocks[k], ring.tb_bytes)
        stream.synchronize()
        t.append((time.perf_counter_ns() - s) / 1e6)
    out[str(it)] = {"median_ms": float(np.median(t[30:])), "p99_ms": float(np.percentile(t[30:], 99))}
a.output.write_text(json.dumps(out, indent=1))
print(json.dumps(out))

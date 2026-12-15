#!/usr/bin/env python3
"""GPU time and memory of the recovery buffers (Section 4.5): the sum of the LLRs of the current transmission and of the earlier
ones for the TBs of one slot, with the earlier entries on the GPU of the recovery or on another GPU of the server.
One entry: the rate-recovered LLRs of one transmission of one TB, (N_cb + 2 Zc) x code blocks, half precision, as the
derate-match output of cuPHY.  usage (container): combine_cost.py --blocks 10 --users 2 --output OUT.json"""
import argparse
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--blocks", type=int, default=10); p.add_argument("--users", type=int, default=2)
p.add_argument("--zc", type=int, default=384); p.add_argument("--n", type=int, default=1000)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
shape = (a.users, a.blocks, 66 * a.zc + 2 * a.zc)
cp.cuda.Device(0).use()
stream = cp.cuda.Stream(non_blocking=True)
out = {"entry_bytes_per_tb": int(np.prod(shape[1:]) * 2), "slot_bytes": 273 * 12 * 14 * 4 * 8, "us": {}}
current = cp.random.standard_normal(shape, dtype=cp.float32).astype(cp.float16)
for where in ("same_gpu", "other_gpu"):
    for earlier in (1, 2, 3):
        with cp.cuda.Device(0 if where == "same_gpu" else 1):
            src = cp.random.standard_normal((earlier,) + shape, dtype=cp.float32).astype(cp.float16)
            cp.cuda.get_current_stream().synchronize()
        local = cp.empty((earlier,) + shape, cp.float16) if where == "other_gpu" else src
        total = cp.empty(shape, cp.float16)
        t = []
        for i in range(a.n + 50):
            s = time.perf_counter_ns()
            with stream:
                if where == "other_gpu":
                    cp.cuda.runtime.memcpyAsync(local.data.ptr, src.data.ptr, src.nbytes, 4, stream.ptr)
                cp.add(current, local[0], out=total)
                for k in range(1, earlier):
                    cp.add(total, local[k], out=total)
            stream.synchronize()
            t.append((time.perf_counter_ns() - s) / 1e3)
        t = np.array(t[50:])
        out["us"][f"{where}_{earlier}"] = {"median": float(np.median(t)), "p99": float(np.percentile(t, 99))}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(out, indent=1))
print(json.dumps(out))

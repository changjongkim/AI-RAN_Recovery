#!/usr/bin/env python3
"""N41: where the L1 of three users loses time on the runtime's GPU ring (N35 found bursts of slow calls only there).
One cell's conventional L1 (slot_radio.conv_path, 20 LDPC iterations, as the runtime) called back to back on one GPU,
with the slot input from (ring) the runtime's GPU ring (cell_ring.CellRing, Fortran-order views of one cudaMalloc),
(fortran) separate Fortran-order arrays, or (c) separate C-order arrays.  Each call is split into its host steps
(the two setup calls of the cuPHY pipeline and the launch) and the GPU time between CUDA events around the call.
usage (slot container, src/runtime/users and /backstop_slot on PYTHONPATH):
       python3 bench_l1b.py --dataset DIR --profile nv_mu3 --input ring --calls 2000 [--gc off]
"""
import argparse
import gc
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np

from aerial.phy5g.config import _pusch_config_to_cuphy
from aerial.pycuphy.util import get_pusch_dyn_prms_phase_2
from aerial.util.cuda import check_cuda_errors
import cuda.bindings.runtime as cudart
from cell_ring import CellRing
from slot_radio import conv_path
from ul_profiles import PROFILES

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--profile", required=True)
parser.add_argument("--input", choices=("ring", "fortran", "c"), default="ring")
parser.add_argument("--calls", type=int, default=2000)
parser.add_argument("--gc", choices=("on", "off"), default="on")
parser.add_argument("--output", type=Path)
parser.add_argument("--ports", default="", help="DMRS ports of the users instead of the profile (N41), e.g. 0,1,2")
args = parser.parse_args()
profile = PROFILES[args.profile]
if args.ports:
    from dataclasses import replace
    profile = replace(profile, ue_dmrs_ports=tuple(int(p) for p in args.ports.split(',')))
meta = json.loads((args.dataset / f"{args.profile}_meta.json").read_text())
tb = int(meta["tb_bytes"])
ring = CellRing(args.dataset, args.profile, 64, 0)
if args.input == "ring":
    slots = ring.views
elif args.input == "fortran":
    slots = [cp.asfortranarray(v.copy()) for v in ring.views]
else:
    slots = [cp.ascontiguousarray(v) for v in ring.views]
stream = cp.cuda.Stream(non_blocking=True)
conv = conv_path(profile, tb, stream, 20)
slot_number = ring.slots[0]
rx = conv.rx
if args.gc == "off":
    gc.disable()


def call(view):
    t = [time.perf_counter()]
    dynamic = _pusch_config_to_cuphy(cuda_stream=rx.cuda_stream, rx_data=[view], slot=slot_number, pusch_configs=conv.configs)
    t.append(time.perf_counter())
    rx.pusch_pipeline.setup_pusch_rx(dynamic)
    t.append(time.perf_counter())
    required = [int(v) for v in dynamic.dataOut.harqBufferSizeInBytes]
    rx._ensure_harq(required)
    for pointer, size in zip(rx._harq_buffers, required):
        check_cuda_errors(cudart.cudaMemsetAsync(pointer, 0, size, rx.cuda_stream))
    dynamic = get_pusch_dyn_prms_phase_2(dynamic, rx._harq_buffers)
    rx.pusch_pipeline.setup_pusch_rx(dynamic)
    t.append(time.perf_counter())
    start, end = cp.cuda.Event(), cp.cuda.Event()
    start.record(stream)
    rx.pusch_pipeline.run_pusch_rx()
    end.record(stream)
    t.append(time.perf_counter())
    end.synchronize()
    t.append(time.perf_counter())
    return [1000 * (t[i + 1] - t[i]) for i in range(4)] + [cp.cuda.get_elapsed_time(start, end), 1000 * (t[-1] - t[0])]


for i in range(20):
    call(slots[i % len(slots)])
rows = np.array([call(slots[i % len(slots)]) for i in range(args.calls)])
names = ["config", "setup1", "setup2", "launch", "gpu", "total"]
slow = rows[:, 5] > 2.5
print(f"{args.profile} ports {[int(p) for p in profile.ue_dmrs_ports]} input {args.input} gc {args.gc}: calls over 2.5 ms {int(slow.sum())} of {len(rows)}")
for j, n in enumerate(names):
    col = rows[:, j]
    print(f"  {n:7s} p50 {np.median(col):6.3f}  p99 {np.percentile(col, 99):6.3f}  max {col.max():7.3f}  "
          f"mean in slow calls {col[slow].mean() if slow.any() else 0:6.3f}")
if args.output:
    np.savez(args.output, rows=rows, names=names)

#!/usr/bin/env python3
"""GPU time of the conventional L1 of one cell (mu_radio.MuConvPath, cuPHY PUSCH with the LDPC limit of its table) with 2-4 users,
called back to back on one GPU with nothing else running (N35: why the L1 of three users is late in the real-time runs).
Each call runs one slot of the runtime dataset and waits for its CRC; prints per-call percentiles and the number of
calls over 2.5 ms.   usage (slot container, src/runtime/users and /backstop_slot on PYTHONPATH):
       python3 bench_l1.py --dataset DIR --profile nv_mu3 --calls 2000
"""
import argparse
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np

from ul_profiles import PROFILES
from mu_radio import MuConvPath

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--profile", required=True)
parser.add_argument("--calls", type=int, default=2000)
parser.add_argument("--save", type=Path)
parser.add_argument("--ring", action="store_true", help="the runtime's GPU ring (cell_ring.CellRing, Fortran-order views)")
args = parser.parse_args()
profile = PROFILES[args.profile]
meta = json.loads((args.dataset / f"{args.profile}_meta.json").read_text())
rx = np.load(args.dataset / f"{args.profile}_rx.npy", mmap_mode="r")
stream = cp.cuda.Stream(non_blocking=True)
conv = MuConvPath(profile, int(meta["tb_bytes"]), stream)
slot_number = int(meta["slots"][0])
if args.ring:
    from cell_ring import CellRing
    ring = CellRing(args.dataset, args.profile, 64, 0)
    slots = ring.views
else:
    slots = [cp.asarray(rx[i]) for i in range(min(64, rx.shape[0]))]
for i in range(20):
    conv.run(slots[i % len(slots)], slot_number)
ms, cbf, crcm = [], [], []
for i in range(args.calls):
    t0 = time.perf_counter()
    conv.run(slots[i % len(slots)], slot_number)
    stream.synchronize()
    ms.append(1000 * (time.perf_counter() - t0))
    cbf.append(conv.last_cb_fail); crcm.append(conv.last_crc_mask)
ms = np.asarray(ms)
if args.save:
    np.savez(args.save, ms=ms, index=np.arange(args.calls) % len(slots), cb_fail=np.asarray(cbf), crc=np.asarray(crcm))
over = ms > 2.5
print(f"{args.profile} ring {args.ring} users {profile.num_ue if hasattr(profile, 'num_ue') else len(profile.ue_dmrs_ports)}: per call ms "
      f"p50 {np.median(ms):.2f} p90 {np.percentile(ms, 90):.2f} p99 {np.percentile(ms, 99):.2f} max {ms.max():.2f}; "
      f"over 2.5 ms {int(over.sum())} of {len(ms)}")

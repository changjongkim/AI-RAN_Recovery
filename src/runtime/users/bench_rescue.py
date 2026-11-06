#!/usr/bin/env python3
"""How many of the TBs the conventional L1 fails each NRx engine decodes, and how long its recovery path takes alone,
on every slot of a runtime dataset (N36: the large NRx with fewer iterations for 3-4 users).

The receivers are the runtime's own (slot_radio.conv_path with 20 LDPC iterations, mu_radio.MuNrxPath in "fast" mode
with 20 LDPC iterations, the channel estimate of REC_LS_FACTOR), on the runtime's GPU ring of the dataset.  A TB counts
as decoded when its CRC passes and its payload is the transmitted one.  The path time is one call of MuNrxPath.run
(copy, NRx, rate recovery, LDPC, CRC) on an otherwise idle GPU, after warm-up.
usage (slot container, src/runtime/users and /backstop_slot on PYTHONPATH, REC_LS_FACTOR set):
       python3 bench_rescue.py --dataset DIR --profile nv_mu4 --engines A.trt B.trt ... --output OUT.json
"""
import argparse
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np

from cell_ring import CellRing
from mu_radio import MuNrxPath, good_mask
from slot_radio import conv_path
from ul_profiles import PROFILES

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--profile", required=True)
parser.add_argument("--engines", nargs="+", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
profile = PROFILES[args.profile]
users = len(profile.ue_dmrs_ports)
meta = json.loads((args.dataset / f"{args.profile}_meta.json").read_text())
count, tb = int(meta["count"]), int(meta["tb_bytes"])
ring = CellRing(args.dataset, args.profile, count, 0)
stream = cp.cuda.Stream(non_blocking=True)
conv = conv_path(profile, tb, stream, 20)
conv_good = []
for i in range(count):
    ok, payload = conv.run(ring.views[i], ring.slots[i])
    conv_good.append(good_mask(conv.last_crc_mask, payload, ring.blocks[i], tb))
conv_good = np.array(conv_good)
full = (1 << users) - 1
failed = int(sum(bin(full & ~g).count("1") for g in conv_good))
result = {"dataset": str(args.dataset), "profile": args.profile, "users": users, "slots": count, "tbs": count * users,
          "conv_failed": failed, "esno_db": sorted(set(meta["esno_db"])), "engines": {}}
print(f"{args.profile}: {count} slots, {count * users} TBs, conventional fails {failed}", flush=True)
for engine in args.engines:
    nrx = MuNrxPath(engine, profile, tb, stream, 20, "fast")
    for i in range(10):
        nrx.run(ring.views[i], ring.slots[i])
    rescued, nrx_ok, ms, trt_good = 0, 0, [], []
    for i in range(count):
        t0 = time.perf_counter()
        ok, payload = nrx.run(ring.views[i], ring.slots[i])
        ms.append(1000 * (time.perf_counter() - t0))
        g = good_mask(nrx.last_crc_mask, payload, ring.blocks[i], tb)
        trt_good.append(g)
        nrx_ok += bin(g).count("1")
        rescued += bin(g & ~int(conv_good[i]) & full).count("1")
    meta_e = json.loads(Path(engine.rsplit(".", 1)[0] + ".json").read_text())
    ms = np.asarray(ms)
    entry = {"iterations": int(meta_e.get("num_it_eval", 8)),   # the published engines have eight "nrx_decoded": nrx_ok, "rescued": rescued,
             "rescued_pct_of_failed": 100.0 * rescued / max(1, failed), "path_ms_median": float(np.median(ms)),
             "path_ms_p99": float(np.percentile(ms, 99))}
    result["engines"][Path(engine).name] = entry
    print(f"  {Path(engine).name:40s} it {entry['iterations']}  rescued {rescued:4d} of {failed} "
          f"({entry['rescued_pct_of_failed']:.1f}%)  NRx decodes {nrx_ok} of {count * users}  "
          f"path alone median {entry['path_ms_median']:.2f} p99 {entry['path_ms_p99']:.2f} ms", flush=True)
    tf_file = args.dataset / f"{args.profile}_nvlabs_tf_ok.npy"
    if tf_file.exists() and np.load(tf_file).any():      # N39: the TF NRx of the same slots, TB by TB
        tf = np.load(tf_file)[:count, :users].astype(bool)
        trt = np.array([[bool((g >> u) & 1) for u in range(users)] for g in trt_good])
        conv_fail = np.array([[not ((int(g) >> u) & 1) for u in range(users)] for g in conv_good])
        entry["tf_decoded"], entry["trt_decoded"] = int(tf.sum()), int(trt.sum())
        entry["both"], entry["tf_only"], entry["trt_only"] = int((tf & trt).sum()), int((tf & ~trt).sum()), int((~tf & trt).sum())
        entry["tf_rescued_pct_of_failed"] = 100.0 * float((tf & conv_fail).sum()) / max(1, int(conv_fail.sum()))
        print(f"    TF NRx decodes {entry['tf_decoded']}, TensorRT {entry['trt_decoded']}, both {entry['both']}, "
              f"TF only {entry['tf_only']}, TensorRT only {entry['trt_only']}; TF rescues "
              f"{entry['tf_rescued_pct_of_failed']:.1f}% of the conventional failures", flush=True)
    del nrx
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=1))

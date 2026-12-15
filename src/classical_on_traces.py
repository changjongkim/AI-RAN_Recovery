#!/usr/bin/env python3
"""E3 (docs/plan_unify_2026-12.md): the receivers of Figures 3 and 11 on the failed TBs of the evaluation itself.

classical_rx.py draws its own slots and takes the failures of the LMMSE receiver of the NVlabs code.  Here every
receiver decodes the slots of the macro (or small-cell) traces in which the conventional receiver of the evaluation
(cuPHY, decode_hist.py conv_t0) failed a TB: the received samples, the bits and the channel that gen_harq.py --save-h
kept are handed to each NVlabs end-to-end model in place of its own source and channel.
usage (from the queue, one process per GPU): classical_on_traces.py --nrx-repo DIR --data data/<NAME> --results results/<NAME>
       --chunks 0,4,8,12 --gpu 0 --output OUT.npz [--channel UMa] [--systems ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--nrx-repo", type=Path, required=True)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--results", type=Path, required=True)
parser.add_argument("--chunks", required=True)
parser.add_argument("--channel", default="UMa")
parser.add_argument("--speed", type=float, default=0.83)
parser.add_argument("--mcs", type=int, default=14)
parser.add_argument("--carrier-ghz", type=float, default=3.5)
parser.add_argument("--systems", default="baseline_lslin_lmmse,baseline_lslin_lmmse@50,lslin_idd3,baseline_lmmse_kbest,baseline_perf_csi_kbest,nrx,nrx_rt")
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--bp-iter", type=int, default=20)
parser.add_argument("--max-slots", type=int, default=0)
parser.add_argument("--gpu", default="0")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.nrx_repo, args.data, args.results, args.output = (x.resolve() for x in (args.nrx_repo, args.data, args.results, args.output))
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, str(args.nrx_repo))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(args.nrx_repo / "scripts")

import numpy as np                      # noqa: E402
import tensorflow as tf                 # noqa: E402

tf.get_logger().setLevel("ERROR")
for device in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(device, True)
tf.random.set_seed(3)
from utils import E2E_Model, Parameters, load_weights   # noqa: E402


def make_config(base, bp_iter):
    text = (Path("../config") / base).read_text()
    label = re.search(r"label\s*=\s*'([^']+)'", text).group(1)
    subs = [(r"(?m)^channel_type_eval\s*=.*", f'channel_type_eval = "{args.channel}"'),
            (r"max_ut_velocity_eval\s*=.*", f"max_ut_velocity_eval = {args.speed}"),
            (r"min_ut_velocity_eval\s*=.*", f"min_ut_velocity_eval = {args.speed}"),
            (r"(?m)^mcs_index\s*=.*", f"mcs_index = [{args.mcs}]"),
            (r"n_size_bwp_eval\s*=.*", "n_size_bwp_eval = 273"),
            (r"(?m)^num_bp_iter\s*=.*", f"num_bp_iter = {bp_iter}"),
            (r"(?m)^carrier_frequency\s*=.*", f"carrier_frequency = {args.carrier_ghz * 1e9:.1f}")]
    for pattern, value in subs:
        text, n = re.subn(pattern, value, text)
        assert n >= 1 or "num_bp_iter" in pattern, pattern
    name = f"cot_{label}_{args.channel}_m{args.mcs}_bp{bp_iter}_p{os.getpid()}.cfg"
    (Path("../config") / (name + ".tmp")).write_text(text)
    (Path("../config") / (name + ".tmp")).rename(Path("../config") / name)
    return name, label


systems = args.systems.split(",")
models, record = {}, {}
for s in systems:
    kind, _, iters = s.partition("@")
    bp = int(iters) if iters else args.bp_iter
    idd = kind.startswith("lslin_idd")
    system = "baseline_lslin_lmmse" if idd else ("nrx" if kind.startswith("nrx") else kind)
    cfg, label = make_config("nrx_rt.cfg" if kind == "nrx_rt" else "nrx_large.cfg", bp)
    params = Parameters(cfg, training=False, system=system, num_tx_eval=2)
    params.batch_size_eval_small = args.batch
    model = E2E_Model(params, training=False, return_tb_status=True)
    model(args.batch, 10.0)
    if kind.startswith("nrx"):
        load_weights(model, f"../weights/{label}_weights")
        model._receiver._neural_rx.num_it = params.num_nrx_iter_eval
    if idd:
        from idd import IddPusch
        model._receiver._receiver = IddPusch(model._receiver._receiver, int(kind[len("lslin_idd"):]), bp,
                                             params.transmitters[0]._num_bits_per_symbol, params.cn_type)
        model(args.batch, 10.0)
    model._channel = lambda inputs: (record["y"], record["h"])
    model._source = lambda shape: record["b"]
    models[s] = model
tb_bits = int(params.transmitters[0]._tb_size)

rows = {"chunk": [], "gen_index": [], "point": [], "l1_ok": []}
good = {s: [] for s in systems}
seconds = {s: 0.0 for s in systems}
for k in [int(c) for c in args.chunks.split(",")]:
    d = args.data / f"c{k}"
    raw, ch = np.load(d / f"s_m{args.mcs}_t0.npz"), np.load(d / "s_h.npz")
    res = np.load(args.results / f"m{args.mcs}_c{k}.npz")
    rx, payload, h_all, point = raw["rx"], raw["payload"], ch["h"], ch["point"]
    l1 = np.ones((len(point), 2), bool)
    l1[res["gen_index"]] = res["conv_t0"]                       # the L1 result in the generator's order
    for q in sorted(set(point.tolist())):
        idx = np.flatnonzero((point == q) & ~l1.all(axis=1))
        if args.max_slots:
            idx = idx[:args.max_slots]
        for i in range(0, len(idx), args.batch):
            sel = idx[i:i + args.batch]
            pad = np.resize(sel, args.batch)                     # the LMMSE estimator of the NVlabs code fixes the batch
            record["y"] = tf.constant(np.transpose(rx[pad], (0, 3, 2, 1))[:, None])
            record["h"] = tf.constant(h_all[pad][:, None])
            record["b"] = tf.constant(np.unpackbits(payload[pad], axis=-1)[..., :tb_bits].astype(np.float32))
            for s in systems:
                t0 = time.perf_counter()
                b, b_hat, crc = models[s](args.batch, float(q))
                ok = tf.logical_and(tf.cast(crc, tf.bool), tf.reduce_all(tf.equal(b, b_hat), axis=-1)).numpy()
                seconds[s] += time.perf_counter() - t0
                good[s].append(ok.reshape(args.batch, -1)[:len(sel)])
            rows["chunk"] += [k] * len(sel); rows["gen_index"] += sel.tolist(); rows["point"] += [q] * len(sel)
            rows["l1_ok"].append(l1[sel])
    fail = ~np.concatenate(rows["l1_ok"])
    print(f"chunk {k}: {fail.sum()} TBs the L1 failed so far; decoded " +
          ", ".join(f"{s} {100 * np.concatenate(good[s])[fail].mean():.1f}%" for s in systems), flush=True)
np.savez(args.output, chunk=rows["chunk"], gen_index=rows["gen_index"], point=rows["point"], l1_ok=np.concatenate(rows["l1_ok"]),
         seconds=json.dumps(seconds), **{f"ok_{s}": np.concatenate(v) for s, v in good.items()})

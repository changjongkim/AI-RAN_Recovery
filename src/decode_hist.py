#!/usr/bin/env python3
"""Decode tables of the closed-loop HARQ runtime (E1) and of the unified figures (E2, docs/plan_unify_2026-12.md).

As decode_harq.py (same receivers, same rate recovery, same IR combining, 20 LDPC iterations), with three additions:
  1. several large engines in one pass (--engines NAME=PATH,...: the published NRx with 8, 6 and 5 iterations);
  2. the recovery of transmission t for every history of earlier recoveries.  The recovery buffer of a TB holds, for
     each earlier transmission j, the LLRs of the NRx when the recovery of j ran, and the LLRs of the L1 when the
     recovery of j was rejected (the L1 always decodes); the NRx LLRs of t are added and the sum is decoded.
       rec_<engine>_t<t>_h<mask>     bit j of mask = 1: the recovery of transmission j ran
     rec_<e>_t<t>_h<all ones> is nrx_c<t> of decode_harq.py;
  3. the noise-plus-interference estimate of the L1 (cuPHY, from the DMRS) per slot and transmission, in dB (noise_db),
     and more LDPC iterations (50) on the LLRs of the L1 (sep50_c0).
Slots in which the L1 (cuPHY) and the real-time NRx decode both TBs at the first transmission need no later decode:
their later entries are stored as decoded and `full` is False.
Per slot the index in the generator's order (gen_index) is stored, to match slots with gen_harq.py --save-h.
usage: decode_hist.py --root DIR --set NAME --mcs 14 --engines it8=/runtime/...trt,it6=... --small-engine SMALL --output OUT.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np

from cell_ring import CellRing
from decode_harq import Combiner, nrx_llrs, on
from probe_ldpc import SeparableConv, fixed_iteration_conv
from slot_radio import nrx_path, result_masks


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--mcs", type=int, default=14)
    p.add_argument("--engines", required=True, help="NAME=PATH,...")
    p.add_argument("--small-engine", default="", help="the real-time NRx (empty: none, cells with four users)")
    p.add_argument("--profile", default="", help="default nv_mu2_m<mcs>")
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--noise-only", action="store_true", help="only the L1 noise estimate of every transmission (E5)")
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    profile = a.profile or f"nv_mu2_m{a.mcs}"
    info = np.load(a.root / f"{a.set}_info.npz")
    gmeta = json.loads(str(info["meta"]))
    rvs = gmeta["rvs"]
    total = len(rvs)
    dirs = [a.root / f"rt_{a.set}_m{a.mcs}_t{t}" for t in range(total)]
    meta = json.loads((dirs[0] / f"{profile}_meta.json").read_text())
    count = min(a.count or meta["count"], meta["count"])
    rings = [CellRing(d, profile, count, 0) for d in dirs]
    first = rings[0]
    prof, users, tb = first.profile, first.profile.num_ue, first.tb_bytes
    order = np.random.default_rng(int(meta.get("shuffle_seed", 73001))).permutation(len(info["point"]))[:count]
    point = info["point"][order]
    assert np.allclose(point, np.asarray(meta["esno_db"][:count]), atol=1e-3), "slot order differs from the dataset"
    keep = {k: info[k][order] for k in ("corr", "change", "gain", "sir", "inr") if k in info.files}

    stream = cp.cuda.Stream(non_blocking=True)
    sep = SeparableConv(prof, tb, stream, a.iterations)
    noise = np.full((count, total), np.nan, np.float32)

    def l1_llrs(view, slot, i, t):
        def run():
            est = sep.estimator.estimate(rx_slot=view, slot=slot, pusch_configs=sep.configs)
            lw, nv = sep.noise.estimate(rx_slot=view, channel_est=est, slot=slot, pusch_configs=sep.configs)
            if a.noise_only:
                return [], nv
            out = sep.equalizer.equalize(rx_slot=view, channel_est=est, lw_inv=lw, noise_var_pre_eq=nv, pusch_configs=sep.configs)[0]
            return [cp.array(x, copy=True) for x in out], nv
        llr, nv = on(stream, run)
        nv = cp.asnumpy(nv) if isinstance(nv, cp.ndarray) else np.asarray(nv)
        noise[i, t] = float(np.asarray(nv, np.float64).reshape(-1)[0])
        return llr

    t0 = time.time()
    if a.noise_only:
        for i in range(count):
            for t in range(total):
                l1_llrs(rings[t].views[i], first.slots[i], i, t)
        np.savez(a.output, point=point, gen_index=order, noise_db=noise, total=total, meta=json.dumps({"mcs": a.mcs, "generator": gmeta}), **keep)
        print(f"{count} slots, noise only, {time.time() - t0:.0f} s, noise (dB) {np.percentile(noise, [5, 50, 95]).round(2).tolist()}")
        return

    conv = fixed_iteration_conv(prof, tb, stream, a.iterations)
    path = lambda engine: nrx_path({"engine": engine, "nrx_ldpc_iterations": a.iterations}, prof, tb, stream)
    big = {}
    for item in a.engines.split(","):
        name, engine = item.split("=")
        big[name] = path(engine)
    small = path(a.small_engine) if a.small_engine else None
    base = next(iter(big.values()))
    comb = {n: Combiner(b, sep, a.iterations) for n, b in big.items()}
    c_sep, c_50, c_small = Combiner(base, sep, a.iterations), Combiner(base, sep, 50), Combiner(small, sep, a.iterations) if small else None

    good = {"conv_t0": None, "sep50_c0": None}
    for t in range(total):
        good[f"sep_c{t}"] = None
        if small:
            good[f"small_c{t}"] = None
        for n in big:
            for h in range(1 << t):
                good[f"rec_{n}_t{t}_h{h}"] = None
    partner_new = bool(gmeta.get("partner_new"))              # user 1 sends a new TB (RV 0) from the second transmission on (gen_harq.py)
    if partner_new:
        for t in range(1, total):                           # only the entry of user 1 is valid: its new TB, decoded alone
            good[f"fresh_l1_t{t}"] = None
            for n in big:
                good[f"fresh_rec_{n}_t{t}"] = None
    good = {k: np.ones((count, users), bool) for k in good}
    cbfail = np.full((count, users), -1, np.int16)
    full = np.zeros(count, bool)
    cb_later = {t: np.full((count, users), -1, np.int16) for t in range(1, total)}

    def mark(name, mask, i):
        good[name][i] = [(mask >> u) & 1 for u in range(users)]

    for i in range(count):
        slot, ref = first.slots[i], first.blocks[i]
        ok, payload = conv.run(rings[0].views[i], slot)
        mark("conv_t0", result_masks(conv, ok, payload, ref, tb)[1], i)
        cbfail[i] = conv.last_cb_fail_by_ue
        view = rings[0].views[i]
        if small:
            s_small = c_small.derate_nrx(nrx_llrs(small, view, slot), rvs[0])
            mark("small_c0", c_small.decode(s_small, rvs[0], ref, tb), i)
        l1 = [c_sep.derate_sep(l1_llrs(view, slot, i, 0), rvs[0])]
        mark("sep_c0", c_sep.decode(l1[0], rvs[0], ref, tb), i)
        if good["conv_t0"][i].all() and (small is None or good["small_c0"][i].all()):
            continue
        full[i] = True
        mark("sep50_c0", c_50.decode(l1[0], rvs[0], ref, tb), i)
        nr = {n: [] for n in big}
        sum_l1 = l1[0]
        for t in range(total):
            view = rings[t].views[i]
            if t:
                llr_t = l1_llrs(view, slot, i, t)
                l1.append(c_sep.derate_sep(llr_t, rvs[t]))
                if partner_new:
                    mark(f"fresh_l1_t{t}", c_sep.decode(c_sep.derate_sep(llr_t, 0), 0, rings[t].blocks[i], tb), i)
                sum_l1 = [x + y for x, y in zip(sum_l1, l1[t])]
                mark(f"sep_c{t}", c_sep.decode(sum_l1, 3, ref, tb), i)
                cbs = c_sep.nrx.crc.crc_checker.get_cb_crcs()       # failed code blocks of the combined decode, per user
                cb_later[t][i] = [int((cp.asnumpy(cp.asarray(x)).reshape(-1) != 0).sum()) for x in cbs][:users]
                if small:
                    s_small = [x + y for x, y in zip(s_small, c_small.derate_nrx(nrx_llrs(small, view, slot), rvs[t]))]
                    mark(f"small_c{t}", c_small.decode(s_small, 3, ref, tb), i)
            for n, b in big.items():
                llr_n = nrx_llrs(b, view, slot)
                nr[n].append(comb[n].derate_nrx(llr_n, rvs[t]))
                if partner_new and t:
                    mark(f"fresh_rec_{n}_t{t}", comb[n].decode(comb[n].derate_nrx(llr_n, 0), 0, rings[t].blocks[i], tb), i)
                for h in range(1 << t):
                    buf = nr[n][t]
                    for j in range(t):
                        buf = [x + y for x, y in zip(buf, (nr[n] if (h >> j) & 1 else l1)[j])]
                    mark(f"rec_{n}_t{t}_h{h}", comb[n].decode(buf, rvs[0] if t == 0 else 3, ref, tb), i)

    np.savez(a.output, point=point, gen_index=order, noise_db=noise, total=total, full=full, cbfail_t0=cbfail, **{f"cbfail_c{t}": v for t, v in cb_later.items()},
             **keep, **good,
             meta=json.dumps({"set": a.set, "mcs": a.mcs, "rvs": rvs, "tb_bytes": int(tb), "generator": gmeta,
                              "engines": a.engines, "small_engine": a.small_engine, "ldpc_iterations": a.iterations}))
    f = ~good["conv_t0"]
    line = {n: round(100 * float(good[f"rec_{n}_t0_h0"][f].mean()), 1) for n in big} if f.any() else {}
    print(f"MCS {a.mcs}: {count} slots in {time.time() - t0:.0f} s, {full.sum()} decoded in full, L1 fails {100 * f.mean():.1f}%, "
          f"NRx decodes of them {line}, noise (dB) {np.nanpercentile(noise, [5, 50, 95]).round(2).tolist()}")


if __name__ == "__main__":
    main()

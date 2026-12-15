#!/usr/bin/env python3
"""Tables and rings of the closed-loop runtime (harq_rt.py) from the outputs of exp/harq_hist.sh.

usage: prepare.py --name macro --sources e2_uma_a:20,e2_uma_b:20 --mcs 14 --ring-chunks 4
writes data/e1/<name>/table_m<mcs>.npz (the slots of all chunks, the kept chunks of the first source first) and
data/e1/<name>/t<t>/nv_mu2_m<mcs>_{rx,tb}.npy, _meta.json (received slots of the first --ring-chunks chunks, every
transmission)."""
import argparse
import json
from pathlib import Path

import numpy as np

REC = Path(__file__).resolve().parents[3]
p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--sources", required=True, help="NAME:CHUNKS,...")
p.add_argument("--mcs", default="14")
p.add_argument("--ring-chunks", type=int, default=4)
p.add_argument("--last", default="", help="NAME:K,K,... chunks placed at the end of the table (the slots kept for profiling)")
p.add_argument("--profile", default="", help="default nv_mu2_m<mcs>")
a = p.parse_args()
out = REC / "data/e1" / a.name
out.mkdir(parents=True, exist_ok=True)
sources = [(s.split(":")[0], int(s.split(":")[1])) for s in a.sources.split(",")]
for mcs in [int(m) for m in a.mcs.split(",")]:
    files = [REC / "results" / n / f"m{mcs}_c{k}.npz" for n, c in sources for k in range(c)]
    if a.last:
        n, ks = a.last.split(":")
        end = [REC / "results" / n / f"m{mcs}_c{k}.npz" for k in ks.split(",")]
        files = [f for f in files if f not in end] + end
    missing = [f.name for f in files if not f.exists()]
    if missing:
        print(f"MCS {mcs}: {len(missing)} chunks missing: {missing[:5]}")
    files = [f for f in files if f.exists()]
    z = [np.load(f, allow_pickle=False) for f in files]
    keys = [k for k in z[0].files if k not in ("meta", "total")]
    np.savez(out / f"table_m{mcs}.npz", **{k: np.concatenate([x[k] for x in z]) for k in keys})
    n_tx = int(z[0]["total"])
    name, prof = sources[0][0], a.profile or f"nv_mu2_m{mcs}"
    for t in range(n_tx):
        d = out / f"t{t}"
        d.mkdir(exist_ok=True)
        dirs = [REC / "data" / name / f"c{k}" / f"rt_s_m{mcs}_t{t}" for k in range(a.ring_chunks)]
        meta = [json.loads((x / f"{prof}_meta.json").read_text()) for x in dirs]
        for part in ("rx", "tb"):
            arr = [np.load(x / f"{prof}_{part}.npy", mmap_mode="r") for x in dirs]
            m = np.lib.format.open_memmap(d / f"{prof}_{part}.npy", mode="w+", dtype=arr[0].dtype,
                                          shape=(sum(len(v) for v in arr),) + arr[0].shape[1:])
            i = 0
            for v in arr:
                m[i:i + len(v)] = v
                i += len(v)
            m.flush()
        head = dict(meta[0])
        head["count"] = sum(x["count"] for x in meta)
        head["slots"] = sum((x["slots"] for x in meta), [])
        head["esno_db"] = sum((x["esno_db"] for x in meta), [])
        (d / f"{prof}_meta.json").write_text(json.dumps(head))
    tab = np.load(out / f"table_m{mcs}.npz")
    assert np.allclose(tab["point"][:head["count"]], head["esno_db"]), "ring and table disagree on the order of the slots"
    print(f"MCS {mcs}: table {len(tab['point'])} slots from {len(files)} files, rings {head['count']} slots x {n_tx} "
          f"transmissions, L1 fails {100 * (~tab['conv_t0']).mean():.1f}%")

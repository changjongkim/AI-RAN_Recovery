#!/usr/bin/env python3
"""The base condition of the paper (macro cell, 3 km/h, MCS 14, Eb/No 6-12 dB) as one set of decoded slots for every section:
the 10,240 slots of e2_uma_a and e2_uma_b, the table of the closed-loop runs, written with the names of decode_harq.py
(results/e2_uma_base_f35/c<k>.npz, .json), so that the replay, the motivation and the server runs use the same TBs and decodes.
They replace n3_uma_v3_cb + n3_uma_v3_more, the same received slots decoded in October (src/analysis/e2_check.py: the first
transmission decodes alike, later transmissions in at least 98.9% of the TBs).  nrx_c<t>: the large NRx (eight iterations) with
the LLRs of every earlier recovery in the buffer."""
import json
from pathlib import Path

import numpy as np

import sys
REC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REC / "src"))
import harq_stats                                             # noqa: E402

out = REC / "results/e2_uma_base_f35"
out.mkdir(exist_ok=True)
files = [REC / "results" / n / f"m14_c{k}.npz" for n in ("e2_uma_a", "e2_uma_b") for k in range(20)]
paths = []
for i, f in enumerate(files):
    z = np.load(f)
    keep = {k: z[k] for k in z.files if k.startswith(("conv_", "sep_c", "small_c")) or k in ("cbfail_t0", "cbfail_c1", "cbfail_c2", "cbfail_c3", "point", "corr", "change", "gain", "total", "meta")}
    keep.update({f"nrx_c{t}": z[f"rec_it8_t{t}_h{(1 << t) - 1}"] for t in range(int(z["total"]))})
    p = out / f"c{i}.npz"
    np.savez(p, **keep)
    paths.append(p)
good, point, corr, change, gain, total, meta = harq_stats.load(paths)
rep = harq_stats.report(good, point, corr, total, {"chunks": [str(p) for p in paths], "generator": meta, "change_median": [float(np.median(change[:, t])) for t in range(total)]})
(REC / "results/e2_uma_base_f35.json").write_text(json.dumps(rep, indent=2))
print(harq_stats.table(rep))

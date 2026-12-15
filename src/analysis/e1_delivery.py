"""Delivery times (ms after the first transmission, inf if lost) of the TBs whose first transmission failed, over the seeds of
one setting of the closed-loop runs (results/e1/<set>_<scheme>[_it?]_g<gpus>c<cells>_s<seed>_work/records.npz)."""
import glob
import json
import re
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "results/e1"


def delivery(name, gpus, cells, scheme, suffix=""):
    out = []
    for f in sorted(glob.glob(str(R / f"{name}_{scheme}*_g{gpus}c{cells}{suffix}_s[1-8].json"))):
        if not re.search(rf"{name}_{scheme}(_it\d)?_g{gpus}c{cells}{suffix}_s\d\.json$", f):
            continue
        cfg = json.load(open(f))["config"]
        tb = np.load(f[:-5] + "_work/records.npz")["tbs"]
        tail = cfg["periods"] - int(np.ceil(60 / cfg["period_ms"]))
        sel = (tb[:, 1] >= cfg["warmup"]) & (tb[:, 1] < tail) & (tb[:, 8] > 0)
        out.append(np.where(tb[sel, 6] < 0, np.inf, tb[sel, 6]))
    return np.sort(np.concatenate(out))

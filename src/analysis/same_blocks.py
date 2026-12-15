#!/usr/bin/env python3
"""Checks that two runs of one condition with the same seeds decoded the same blocks the same way (chunk by chunk,
every per-block array both runs have, e.g. conv_t0, nrx_c0, sep_c1).  Prints the share of equal entries per array.
usage: same_blocks.py RESULTS_DIR_A RESULTS_DIR_B"""
import glob
import os
import sys

import numpy as np

a_dir, b_dir = sys.argv[1:3]
equal, total = {}, {}
for fa in sorted(glob.glob(f"{a_dir}/c*.npz")):
    fb = os.path.join(b_dir, os.path.basename(fa))
    if not os.path.exists(fb):
        continue
    a, b = np.load(fa), np.load(fb)
    for k in a.files:
        if k in b.files and k.startswith(("conv_", "sep_", "nrx_", "small_", "irc_")) and a[k].shape == b[k].shape:
            equal[k] = equal.get(k, 0) + int((a[k] == b[k]).sum())
            total[k] = total.get(k, 0) + a[k].size
for k in sorted(total):
    print(f"{k}: {equal[k]}/{total[k]} equal ({100 * equal[k] / total[k]:.2f}%)")
print("SAME" if total and all(equal[k] == total[k] for k in total) else "DIFFERENT")

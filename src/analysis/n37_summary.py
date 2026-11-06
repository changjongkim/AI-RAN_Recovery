#!/usr/bin/env python3
"""N31/N34/N37 summary for Section 5.7 (TDD pattern DDSUU in the real-time runs, four GPUs, 6 s per run): per setting,
cells and seed, the L1 results on time, the failed TBs, and the failed TBs recovered on time.  Settings: L1 only,
Reverb with the recoveries at the same GPU priority as the L1 (the runs of Figure 14), Reverb with the recoveries at a
lower MPS priority, and DDDSU through the same pattern mask as the check of the mask.  Writes results/n37/summary.json
and summary.txt.   usage: python3 src/analysis/n37_summary.py"""
import glob
import json
import re

RAW = "/pscratch/sd/s/sgkim/kcj/airan_cloudlab/results/backstop_slot/raw"
ARR = "arrivalpred60arrivalmargin015"
SETTINGS = {"l1_only": "rec16offb68g4p12000d110_f35tDDSUUs{s}_c{c}_off_none",
            "same_priority": f"rec16allb68g4p12000d110_f35{ARR}tDDSUUs{{s}}_c{{c}}_rescue_none",
            "low_priority": f"rec16allb68g4p12000d110_f35{ARR}tDDSUUplos{{s}}_c{{c}}_rescue_none",
            "low_priority_slice": f"rec16allb68g4p12000d110_f35{ARR}tDDSUUplosl28s{{s}}_c{{c}}_rescue_none",
            "dddsu_mask": f"rec16allb68g4p12000d110_f35{ARR}tDDDSUs{{s}}_c{{c}}_rescue_none"}
out, txt = {}, ["N37: DDSUU on four GPUs, 6 s per run: setting, cells, seed, L1 on time (%), failed TBs, recovered on time (%)"]
for name, pattern in SETTINGS.items():
    out[name] = {}
    for c in (4, 8, 12, 16, 20, 24):
        for s in (1, 2, 3):
            files = sorted(glob.glob(f"{RAW}/{pattern.format(s=s, c=c)}_j*.json"), key=lambda f: int(re.search(r"_j(\d+)\.json", f).group(1)))
            if not files:
                continue
            a = json.load(open(files[-1]))["all"]
            fails = round(a["tbs"] * (1 - a["conv_crc_pass"]))
            row = {"l1_on_time_pct": 100 * (1 - a["late_tbs"] / a["tbs"]), "failed": fails,
                   "recovered_pct": 100 * a.get("nrx_rescues_on_time", 0) / max(1, fails), "runs": a.get("nrx_runs", 0),
                   "file": files[-1].split("/")[-1]}
            out[name].setdefault(str(c), {})[str(s)] = row
            txt.append(f"  {name:14s} {c:3d} s{s}  {row['l1_on_time_pct']:6.2f}  {fails:6d}  {row['recovered_pct']:5.1f}")
json.dump(out, open("results/n37/summary.json", "w"), indent=1)
open("results/n37/summary.txt", "w").write("\n".join(txt) + "\n")
print("\n".join(txt))

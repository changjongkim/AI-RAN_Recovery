#!/usr/bin/env python3
"""AI inference next to the closed-loop runs (review 30): Qwen2.5-1.5B prefill without a pause on one GPU, as an AI-RAN server
uses the GPU time that the RAN leaves.  The process has a fixed MPS share of the GPU (config ai.pct, 60 as in the proof of concept
of NVIDIA) and the lower MPS client priority, for every scheme the same.  It counts the prompt tokens that end during the run.
Started by harq_rt.py (launch) when the configuration has "ai"; model code: airan_cloudlab qwen_pieces.py (read only)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_pieces import QwenPieces  # noqa: E402
from harq_rt import H_ABORT, MS, State, now  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True); p.add_argument("--state"); p.add_argument("--work", type=Path)
p.add_argument("--slot", type=int); p.add_argument("--gpu", type=int)
a = p.parse_args()
cfg = json.loads(a.config.read_text())
chunk, prompt = int(cfg["ai"].get("chunk", 512)), int(cfg["ai"].get("prompt", 1024))
st = State(a.state, cfg["cells"], cfg["periods"], cfg["lanes"])
run = QwenPieces("Qwen/Qwen2.5-1.5B", a.gpu, chunk=chunk, max_ctx=prompt)
rng = torch.Generator(device="cpu").manual_seed(7 + a.gpu)
tokens = [torch.randint(0, 32000, (prompt,), generator=rng).to(run.device) for _ in range(8)]
units = run.units_for(prompt)


def request(k):
    run.load_prompt(tokens[k % 8])
    for name, c in units:
        run.launch(name, c)
        if name.startswith("layer") and int(name[5:]) % 7 == 6:
            run.stream.synchronize()                  # a few layers at a time in the queue of the GPU
    run.stream.synchronize()


for k in range(10):
    request(k)
st.ready(a.slot)
epoch = st.epoch()
first, last = epoch + cfg["warmup"] * int(cfg["period_ms"] * MS), epoch + cfg["periods"] * int(cfg["period_ms"] * MS)
ends, k = [], 0
while now() < last and not st.header[H_ABORT]:
    request(k); k += 1
    ends.append(now())
ends = np.asarray(ends)
inside = ends[(ends >= first) & (ends <= last)]
(a.work / f"ai{a.gpu}.json").write_text(json.dumps({
    "requests": int(len(inside)), "tokens_per_s": float((len(inside) - 1) * prompt / ((inside[-1] - inside[0]) / 1e9)) if len(inside) > 1 else 0.0,
    "request_ms": [float(x) for x in np.percentile(np.diff(inside) / MS, [50, 99])] if len(inside) > 2 else None}))

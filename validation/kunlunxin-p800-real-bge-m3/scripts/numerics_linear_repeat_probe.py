#!/usr/bin/env python3
"""Repeat the same F.linear call under native / FAST(1) / FAST(0) and record per-call error."""
import argparse, json, os, sys
import torch
sys.path.insert(0, "/workspace/evidence")
from bge_numerics_common import setup
from flagscale.train.train_retrieval import autocast_context

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True); ap.add_argument("--capture", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--calls", type=int, default=4)
a = ap.parse_args()
dev, _, _ = setup("/workspace/FlagScale-stock", "cuda", None, 42)
r = torch.load(a.capture, map_location="cpu", weights_only=False, mmap=True)
x = r["x"].to(dev); w = r["weights"]["query"].to(dev); b = r["biases"]["query"].to(dev)
ref = r["model_outputs"]["query"].double()
calls = []
with torch.no_grad(), autocast_context(dev, "bf16"):
    for i in range(a.calls):
        y = torch.nn.functional.linear(x, w, b)
        d = y.double().cpu().flatten() - ref.flatten()
        calls.append({"call": i, "l2_rel": float(d.norm() / ref.norm()), "max_abs": float(d.abs().max())})
out = {"label": a.label, "env": {k: os.environ.get(k) for k in ("XMLIR_MATMUL_FAST_MODE", "XMLIR_MATMUL_FAST_TUNE", "XMLIR_USE_HYDRA_LINEAR", "KLX_USE_AUTOTUNE")}, "calls": calls}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out))

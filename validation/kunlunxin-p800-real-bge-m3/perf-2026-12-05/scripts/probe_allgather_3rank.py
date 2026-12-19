#!/usr/bin/env python3
"""Isolated 3-rank XCCL all-gather probe for the Issue #9 timeout sizes."""
import argparse
import time

import torch
from omegaconf import OmegaConf

from flagscale.train.train_retrieval import init_distributed

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", default="4204892,88483842")
ap.add_argument("--iters", type=int, default=1)
a = ap.parse_args()
rank, world, dev, platform = init_distributed(OmegaConf.create({"device_type": "cuda"}))
print(f"rank={rank} world={world} dev={dev} platform={platform.name() if platform else None}", flush=True)
for text in a.sizes.split(","):
    size = int(text)
    inp = torch.ones(size, device=dev, dtype=torch.bfloat16)
    out = torch.empty(size * world, device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.time()
    torch.distributed.all_gather_into_tensor(out, inp)
    torch.cuda.synchronize()
    dt = time.time() - t0
    ok = bool(torch.all(out == 1).item())
    print(f"rank={rank} size={size} out={size * world} all_gather_s={dt:.3f} output_ok={ok}",
          flush=True)
    if not ok:
        raise RuntimeError(f"all-gather output validation failed at size {size}")

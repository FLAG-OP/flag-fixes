#!/usr/bin/env python3
"""Single-card step trace for issue #9 performance localization.

Runs the same real micro-batch through the trainer's forward/backward in one configuration,
records the cold (compile/autotune) step separately from warm steps, and profiles one warm step.
The output keeps kernel-level device times so a slow GELU or GEMM kernel can be separated from
host launch / synchronization time.

    python3 numerics_perf_trace.py --label gelu --batch-index 23 --out DIR \
        --flagscale-root /workspace/FlagScale --flaggems-root /workspace/FlagGems-fixed/src \
        --flaggems-include gelu,gelu_backward

Run each configuration in a fresh process and point TRITON_CACHE_DIR / FLAGGEMS_CACHE_DIR /
TORCH_EXTENSIONS_DIR at a per-config directory to compare the same cache state.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    from bge_numerics_common import build, env_snapshot, setup
    from flagscale.train.train_retrieval import autocast_context

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch-index", type=int, default=23)
    ap.add_argument("--warm-steps", type=int, default=4)
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--flaggems-root", default=None)
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    dev, platform, gems_enabled = setup(a.flagscale_root, "cuda", a.flaggems_include, a.seed)
    B = build(a.conf, dev)
    cfg, model = B["cfg"], B["model"]
    dtype_name = str(cfg.model.get("torch_dtype", "bf16"))
    temperature = float(cfg.temperature)
    from bge_numerics_common import forward_with_capture

    stream = iter(B["loaders"][0])
    batch = None
    for _ in range(a.batch_index + 1):
        batch = next(stream)
    model.train()

    def one_step():
        model.zero_grad(set_to_none=True)
        with autocast_context(dev, dtype_name):
            cap = forward_with_capture(model, batch, dev, temperature)
        loss = cap["loss"]
        loss.backward()
        return float(loss.detach())

    # cold step: JIT compile / autotune / first kernel selection
    torch.cuda.synchronize(); t0 = time.time()
    loss = one_step()
    torch.cuda.synchronize(); cold_ms = (time.time() - t0) * 1000

    warm = []
    for i in range(a.warm_steps):
        torch.cuda.synchronize(); t0 = time.time()
        loss = one_step()
        torch.cuda.synchronize(); wall_ms = (time.time() - t0) * 1000
        warm.append({"step": i + 1, "wall_ms": round(wall_ms, 1), "loss": loss})
        print(f"{a.label} warm {i + 1}: {wall_ms:.1f} ms loss {loss:.6f}", flush=True)

    profile = None
    try:
        from torch.profiler import ProfilerActivity, profile as torch_profile
        os.makedirs(a.out, exist_ok=True)
        trace_path = os.path.join(a.out, f"{a.label}.trace.json")
        with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
            one_step()
            torch.cuda.synchronize()
        prof.export_chrome_trace(trace_path)
        kernels = []
        for row in prof.key_averages():
            device_us = float(getattr(row, "self_device_time_total", 0.0) or getattr(row, "self_cuda_time_total", 0.0))
            if device_us <= 0:
                continue
            kernels.append({"name": row.key, "calls": int(row.count), "device_us": round(device_us, 1)})
        kernels.sort(key=lambda x: x["device_us"], reverse=True)
        profile = {"trace": os.path.basename(trace_path), "kernels_top": kernels[:25],
                   "device_us_total": round(sum(k["device_us"] for k in kernels), 1)}
    except Exception as error:  # noqa: BLE001 - record the profiler limitation instead of hiding it
        profile = {"error": f"{type(error).__name__}: {error}"}

    walls = [w["wall_ms"] for w in warm]
    result = {"label": a.label, "batch_index": a.batch_index, "gems_enabled": bool(gems_enabled),
              "flagscale_root": a.flagscale_root, "flaggems_include": a.flaggems_include,
              "env_snapshot": env_snapshot(), "cold_step_ms": round(cold_ms, 1),
              "warm_steps": warm, "warm_median_ms": round(statistics.median(walls), 1) if walls else None,
              "profile": profile,
              "cache_dirs": {k: os.environ.get(k) for k in ("TRITON_CACHE_DIR", "FLAGGEMS_CACHE_DIR", "TORCH_EXTENSIONS_DIR")}}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.label}.json")
    json.dump(result, open(path, "w"), indent=1)
    print(f"{a.label}: cold {cold_ms:.1f} ms, warm median {result['warm_median_ms']} ms -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

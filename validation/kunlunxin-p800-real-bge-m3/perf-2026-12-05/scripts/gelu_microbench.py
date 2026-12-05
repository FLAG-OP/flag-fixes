#!/usr/bin/env python3
"""GELU forward/backward microbenchmark across the BGE-M3 intermediate shapes.

Runs the exact `aten::gelu(approximate='none')` path used by XLM-R.  With
--flaggems it enables only the GELU ops (as the training config does); with
--fixed it expects /workspace/FlagGems-fixed/src to be first on PYTHONPATH.
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record(); torch.cuda.synchronize()
    return t0.elapsed_time(t1) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--flaggems", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--lengths", default="32,64,128,256,512")
    a = ap.parse_args()
    if a.flaggems:
        os.environ.setdefault("GEMS_VENDOR", "kunlunxin")
        import flag_gems
        flag_gems.only_enable(include=["gelu", "gelu_backward"])
    rows = []
    for L in [int(x) for x in a.lengths.split(",")]:
        shape = (10, L, 4096)
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        g = torch.ones_like(x)
        with torch.no_grad():
            y = F.gelu(x)
        def fwd_fn():
            with torch.no_grad():
                F.gelu(x)
        def bwd_fn():
            torch.autograd.grad(y, x, g, retain_graph=True)
        fwd = bench(fwd_fn, iters=a.iters)
        bwd = bench(bwd_fn, iters=a.iters)
        rows.append({"shape": list(shape), "numel": x.numel(),
                     "fwd_ms": round(fwd, 4), "bwd_ms": round(bwd, 4),
                     "fwd_bwd_ms": round(fwd + bwd, 4)})
        print(f"L={L:4d} numel={x.numel():9d} fwd {fwd:8.3f} ms bwd {bwd:8.3f} ms", flush=True)
        del x, y, g
        torch.cuda.empty_cache()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, a.label + ".json")
    json.dump({"label": a.label, "flaggems": a.flaggems, "rows": rows}, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()

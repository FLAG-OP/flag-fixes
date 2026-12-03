#!/usr/bin/env python3
"""Single-operator forward/backward probe for issue #9 backward localization.

Runs one GELU or one linear layer with fixed input/grad_output on the device, under the native or
candidate configuration, and saves the forward output plus input/weight gradients.  Comparing two
probe files isolates the operator's own backward from the rest of the model, which a full-model
gradient comparison cannot do.

    python3 numerics_backward_probe.py --op gelu --label native --out DIR --flagscale-root /workspace/FlagScale-stock
    python3 numerics_backward_probe.py --op linear --label gemm --out DIR \
        --flagscale-root /workspace/FlagScale-stock
    python3 numerics_backward_probe.py compare --ref DIR/native/gelu.pt --tgt DIR/gelu/gelu.pt --out DIR/native_vs_gelu.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build_tensors(dev, op):
    g = torch.Generator("cpu").manual_seed(20261203)
    if op == "bmm":
        x = torch.randn(120, 512, 64, generator=g).bfloat16().to(dev)
        w = torch.randn(120, 64, 512, generator=g).bfloat16().to(dev)
        grad_out = torch.randn(120, 512, 512, generator=g).bfloat16().to(dev)
        x.requires_grad_(True); w.requires_grad_(True)
        return {"x": x, "w": w, "grad_out": grad_out}
    if op == "qkv":
        x = torch.randn(10, 512, 1024, generator=g).bfloat16().to(dev)
        w = torch.randn(3072, 1024, generator=g).bfloat16().to(dev)
        b = torch.randn(3072, generator=g).bfloat16().to(dev)
        grad_out = torch.randn(10, 512, 3072, generator=g).bfloat16().to(dev)
        x.requires_grad_(True); w.requires_grad_(True); b.requires_grad_(True)
        return {"x": x, "w": w, "b": b, "grad_out": grad_out}
    if op == "sdpa":
        q = torch.randn(10, 12, 512, 64, generator=g).bfloat16().to(dev)
        k = torch.randn(10, 12, 512, 64, generator=g).bfloat16().to(dev)
        v = torch.randn(10, 12, 512, 64, generator=g).bfloat16().to(dev)
        grad_out = torch.randn(10, 12, 512, 64, generator=g).bfloat16().to(dev)
        for t in (q, k, v):
            t.requires_grad_(True)
        return {"q": q, "k": k, "v": v, "grad_out": grad_out}
    in_dim = 4096 if op == "linear_out" else 1024
    x = torch.randn(10, 512, in_dim, generator=g).bfloat16().to(dev)
    out_dim = 4096 if op == "linear_big" else 1024
    grad_out = torch.randn(10, 512, out_dim, generator=g).bfloat16().to(dev)
    x.requires_grad_(True)
    if op in ("gelu", "gelu_backward"):
        return {"x": x, "grad_out": grad_out}
    w = torch.randn(out_dim, in_dim, generator=g).bfloat16().to(dev)
    b = torch.randn(out_dim, generator=g).bfloat16().to(dev)
    w.requires_grad_(True); b.requires_grad_(True)
    return {"x": x, "w": w, "b": b, "grad_out": grad_out}


def run(a) -> int:
    from bge_numerics_common import setup
    from flagscale.train.train_retrieval import autocast_context
    import torch.nn.functional as F

    dev, platform, gems = setup(a.flagscale_root, "cuda", a.flaggems_include, a.seed)
    t = build_tensors(dev, a.op)
    torch.cuda.synchronize()
    with autocast_context(dev, "bf16"):
        if a.op == "gelu":
            y = F.gelu(t["x"])
        elif a.op == "gelu_backward":
            y = torch.ops.aten.gelu_backward(t["grad_out"], t["x"], approximate="none")
        elif a.op == "bmm":
            y = torch.bmm(t["x"], t["w"])
        elif a.op == "sdpa":
            y = F.scaled_dot_product_attention(t["q"], t["k"], t["v"])
        else:
            y = F.linear(t["x"], t["w"], t["b"])
    if a.op != "gelu_backward":
        y.backward(t["grad_out"])
    torch.cuda.synchronize()
    rec = {"op": a.op, "label": a.label, "gems_enabled": bool(gems), "y": y.detach().float().cpu()}
    for key in ("x", "w", "b", "q", "k", "v"):
        if t.get(key) is not None and t[key].grad is not None:
            rec[f"grad_{key}"] = t[key].grad.detach().float().cpu()
    os.makedirs(os.path.join(a.out, a.label), exist_ok=True)
    path = os.path.join(a.out, a.label, f"{a.op}.pt")
    torch.save(rec, path)
    print(f"{a.label} {a.op}: saved {path}; y_norm {float(y.float().norm()):.6g}", flush=True)
    return 0


def diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    x = a.detach().double().flatten(); y = b.detach().double().flatten()
    nf = int((~torch.isfinite(x)).sum() + (~torch.isfinite(y)).sum())
    if nf:
        return {"nonfinite": nf, "l2_rel": None, "max_abs": None, "cosine": None}
    d = x - y; ny = float(y.norm())
    return {"l2_rel": float(d.norm()) / ny if ny > 0 else None, "max_abs": float(d.abs().max()) if d.numel() else 0.0,
            "ref_norm": ny, "diff_norm": float(d.norm()),
            "cosine": float((x * y).sum()) / (float(x.norm()) * ny) if nx_ok(x, y) else None, "nonfinite": 0}


def nx_ok(x, y):
    return float(x.norm()) > 0 and float(y.norm()) > 0


def compare(a) -> int:
    ref = torch.load(a.ref, map_location="cpu", weights_only=False, mmap=True)
    tgt = torch.load(a.tgt, map_location="cpu", weights_only=False, mmap=True)
    if ref["op"] != tgt["op"]:
        print("FAILED: operator differs", file=sys.stderr); return 2
    keys = [k for k in ref if k.startswith("grad_")] + ["y"]
    out = {"op": ref["op"], "ref": ref["label"], "tgt": tgt["label"], "metrics": {}}
    for key in keys:
        if key not in tgt:
            out["metrics"][key] = {"missing_in_target": True}
        else:
            out["metrics"][key] = diff(ref[key], tgt[key])
    json.dump(out, open(a.out, "w"), indent=1)
    for key, m in out["metrics"].items():
        rel = "None" if m.get("l2_rel") is None else f"{m['l2_rel']:.6e}"
        print(f"  {key:<12} l2_rel {rel:<12} max_abs {m.get('max_abs')}")
    print(f"saved {a.out}")
    return 0 if all(m.get("nonfinite", 0) == 0 for m in out["metrics"].values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--op", choices=["gelu", "gelu_backward", "linear", "linear_big", "linear_out", "qkv", "bmm", "sdpa"], required=True)
    r.add_argument("--label", required=True); r.add_argument("--out", required=True)
    r.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    r.add_argument("--flaggems-include", default=None)
    r.add_argument("--seed", type=int, default=42)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True); c.add_argument("--tgt", required=True); c.add_argument("--out", required=True)
    a = ap.parse_args()
    return run(a) if a.mode == "run" else compare(a)


if __name__ == "__main__":
    raise SystemExit(main())

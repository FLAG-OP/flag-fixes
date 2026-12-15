"""Replay captured layer-23 GELU backward: compare native ACLNN vs FlagGems triton vs FP32.

Usage:
  native: python3 replay_gelu_bwd.py --mode native --data results/gelu_bwd_replay_data.pt --out results/gelu_bwd_dx_native.pt
  gems:   PYTHONPATH=<tree>/src python3 replay_gelu_bwd.py --mode gems --data results/gelu_bwd_replay_data.pt --out results/gelu_bwd_dx_gems.pt
  compare: python3 replay_gelu_bwd.py --mode compare --native results/gelu_bwd_dx_native.pt --gems results/gelu_bwd_dx_gems.pt --data results/gelu_bwd_replay_data.pt
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="", choices=["", "native", "gems", "compare"])
ap.add_argument("--data", default="results/gelu_bwd_replay_data.pt")
ap.add_argument("--out", default="")
ap.add_argument("--native", default="")
ap.add_argument("--gems", default="")
args = ap.parse_args()

data = torch.load(args.data, map_location="cpu", weights_only=False)
x = data["x"].to("npu", torch.bfloat16)
dy = data["dy"].to("npu", torch.bfloat16)

if args.mode == "native":
    import torch_npu  # noqa
    dx = torch.ops.aten.gelu_backward(dy, x)
    torch.npu.synchronize()
    torch.save({"dx": dx.cpu().clone()}, args.out)
    print(f"[native] dx sha16: {hashlib.sha256(dx.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]}")
    sys.exit(0)

if args.mode == "gems":
    import flag_gems
    flag_gems.only_enable(include=["gelu_backward"])
    dx = torch.ops.aten.gelu_backward(dy, x)
    torch.npu.synchronize()
    torch.save({"dx": dx.cpu().clone()}, args.out)
    print(f"[gems] dx sha16: {hashlib.sha256(dx.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]}")
    sys.exit(0)

if args.mode == "compare":
    nd = torch.load(args.native, map_location="cpu", weights_only=False)
    gd = torch.load(args.gems, map_location="cpu", weights_only=False)
    dx_n = nd["dx"].float()
    dx_g = gd["dx"].float()
    d = (dx_g - dx_n).abs()
    out = {
        "native_vs_gems": {
            "max_abs_diff": round(float(d.max()), 9),
            "rel_l2": round(float((dx_g.double() - dx_n.double()).norm() / dx_n.double().norm().clamp_min(1e-30)), 9),
            "first_oot_2e-2_flat_idx": [int(x) for x in (d > 2e-2).nonzero()[:1][0]] if (d > 2e-2).any() else None,
            "oot_count_2e-2": int((d > 2e-2).sum()),
        }
    }
    # FP64 math reference (CPU, erf is available in torch on CPU)
    import math
    x_cpu_f64 = data["x"].double()
    dy_cpu_f64 = data["dy"].double()
    # gelu backward: dx = dy * (phi(x) + x * pdf(x)) where phi = 0.5*(1+erf(x/sqrt(2))), pdf = exp(-x^2/2)/sqrt(2*pi)
    import math as _m
    _sqrt2 = math.sqrt(2.0)
    _invsqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    xf = x_cpu_f64.numpy()
    from scipy.special import erf as _erf
    phi = 0.5 * (1.0 + _erf(xf / _sqrt2))
    pdf = torch.exp(-0.5 * x_cpu_f64 ** 2) / math.sqrt(2.0 * math.pi)
    dx_fp64 = dy_cpu_f64 * (torch.erf(x_cpu_f64 / _sqrt2).mul(0.5).add(0.5) + x_cpu_f64 * pdf)
    # native vs FP32 (CPU)
    dx_n_cpu = dx_n.double()
    dx_g_cpu = dx_g.double()
    d_native_ref = (dx_n_cpu - dx_fp64).abs()
    d_gems_ref = (dx_g_cpu - dx_fp64).abs()
    out["native_vs_fp64_ref"] = {"max_abs": round(float(d_native_ref.max()), 9), "rel_l2": round(float((dx_n_cpu.double() - dx_fp64).norm() / dx_fp64.norm().clamp_min(1e-30)), 9)}
    out["gems_vs_fp64_ref"] = {"max_abs": round(float(d_gems_ref.max()), 9), "rel_l2": round(float((dx_g_cpu.double() - dx_fp64).norm() / dx_fp64.norm().clamp_min(1e-30)), 9)}
    # per-element comparison at max diff position
    max_flat_idx = int(d.view(-1).argmax())
    out["max_diff_position"] = {"native_val": float(dx_n.flatten()[max_flat_idx]), "gems_val": float(dx_g.flatten()[max_flat_idx]), "fp64_val": float(dx_fp64.flatten()[max_flat_idx])}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1)[:1500])
    sys.exit(0)

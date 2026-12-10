#!/usr/bin/env python3
"""Compute GELU backward dx from captured x/dy in native or FlagGems mode."""
import argparse
import json
import os

import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-dx", required=True)
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    a = ap.parse_args()

    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bge_numerics_common import setup

    _dev, _platform, gems = setup(a.flagscale_root, "cuda", a.flaggems_include, 42)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    cap = torch.load(a.capture, map_location="cpu", weights_only=False)
    out, saved = {}, {}
    for name, rec in cap["layers"].items():
        x = rec["x"].to(dtype).contiguous().requires_grad_(True)
        dy = rec["dy"].to(dtype).contiguous()
        y = F.gelu(x, approximate="none")
        dx, = torch.autograd.grad(y, x, dy)
        out[name] = {"shape": list(rec["shape"]), "dtype": str(dtype), "gems": bool(gems),
                     "dx_norm": round(float(dx.float().norm()), 8),
                     "dx_sha16": hashlib_digest(dx)}
        saved[name] = dx.detach().float().contiguous()
        print(f"layer {name}: dtype={dtype} gems={bool(gems)} |dx|={out[name]['dx_norm']:.8g}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    torch.save(saved, a.save_dx)
    print("saved", a.out, a.save_dx, flush=True)


def hashlib_digest(t):
    import hashlib
    h = hashlib.sha256()
    h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    main()

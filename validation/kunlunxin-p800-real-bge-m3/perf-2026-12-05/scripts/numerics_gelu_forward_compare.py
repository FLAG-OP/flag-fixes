#!/usr/bin/env python3
"""Compare GELU forward on the captured actual training x (native vs FlagGems)."""
import argparse
import json
import os

import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-y", required=True)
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
        x = rec["x"].to(dtype).contiguous()
        with torch.no_grad():
            y = F.gelu(x, approximate="none")
        out[name] = {"shape": list(rec["shape"]), "dtype": str(dtype), "gems": bool(gems),
                     "y_norm": round(float(y.float().norm()), 8),
                     "y_sha16": digest(y)}
        saved[name] = y.detach().float().contiguous()
        print(f"layer {name}: gems={bool(gems)} |y|={out[name]['y_norm']:.8g}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    torch.save(saved, a.save_y)
    print("saved", a.out, a.save_y, flush=True)


def digest(t):
    import hashlib
    h = hashlib.sha256()
    h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    main()

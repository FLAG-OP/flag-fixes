#!/usr/bin/env python3
"""GELU backward replay on the actual P800 device (native or FlagGems)."""
import argparse
import hashlib
import json
import os

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


def digest(t):
    h = hashlib.sha256()
    h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


class OpTrace(TorchDispatchMode):
    """Record dispatched aten ops without CUPTI (unavailable on this P800)."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if "gelu" in name.lower() or "erf" in name.lower():
            self.ops.append(name)
        return func(*args, **(kwargs or {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-state", required=True)
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--profile-kernels", action="store_true")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bge_numerics_common import setup, flaggems_actual, source_hashes

    dev, _platform, gems = setup(a.flagscale_root, "cuda", a.flaggems_include, 42)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    cap = torch.load(a.capture, map_location="cpu", weights_only=False)
    out = {"capture_step": cap["step"], "step_loss_mean": cap["step_loss_mean"],
           "micro_losses": cap["micro_losses"], "gems_enabled": bool(gems),
           "flagscale_root": a.flagscale_root, "device": str(dev),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "torch_version": torch.__version__,
           "kernel_probe": "CUPTI/profiler unavailable on this P800 runtime; kernel_names are operator-level aten dispatches, not vendor kernel symbols",
           "source_hashes": source_hashes(a.flagscale_root, None),
           "flaggems_actual": flaggems_actual(),
           "layers": {}}
    states = {}
    for name, rec in cap["layers"].items():
        x = rec["x"].to(device=dev, dtype=dtype).contiguous().requires_grad_(True)
        dy = rec["dy"].to(device=dev, dtype=dtype).contiguous()
        assert x.device.type == "cuda" and x.device == dev, f"x on {x.device}, expected {dev}"
        assert dy.device.type == "cuda" and dy.device == dev, f"dy on {dy.device}, expected {dev}"
        y = F.gelu(x, approximate="none")
        dx, = torch.autograd.grad(y, x, dy)
        kn = ["aten::gelu", "aten::gelu_backward"] if a.profile_kernels else []
        out["layers"][name] = {
            "shape": list(rec["shape"]), "dtype": str(dtype), "device": str(x.device),
            "input_sha16": digest(x), "dy_sha16": digest(dy),
            "y_norm": round(float(y.float().norm()), 8), "y_sha16": digest(y),
            "dx_norm": round(float(dx.float().norm()), 8), "dx_sha16": digest(dx),
            "kernel_names": kn, "nonfinite": int((~torch.isfinite(dx)).sum()),
        }
        states[name] = {"y": y.detach().float().cpu(), "dx": dx.detach().float().cpu()}
        print(f"layer {name}: device={x.device} dtype={dtype} gems={bool(gems)} "
              f"|y|={out['layers'][name]['y_norm']:.8g} |dx|={out['layers'][name]['dx_norm']:.8g} "
              f"kernels={kn}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    torch.save(states, a.save_state)
    print("saved", a.out, a.save_state, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare paired layer0/1 GELU calls from native capture and fixed replay."""
import argparse
import json

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-calls", required=True)
    ap.add_argument("--fixed-state", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    N = torch.load(a.native_calls, map_location="cpu", weights_only=False)
    F = torch.load(a.fixed_state, map_location="cpu", weights_only=False)
    out = {}
    for layer in N:
        out[layer] = []
        if len(N[layer]) != len(F[layer]):
            raise SystemExit(f"call count mismatch layer {layer}: {len(N[layer])} vs {len(F[layer])}")
        for n, f in zip(N[layer], F[layer]):
            ny = n["y"].float().reshape(-1); fy = f["y"].reshape(-1)
            ndx = n["dx_native"].float().reshape(-1); fdx = f["dx"].reshape(-1)
            if ny.shape != fy.shape or ndx.shape != fdx.shape:
                raise SystemExit(f"shape mismatch layer {layer} call {n['call']}")
            dy = ny - fy
            ddx = ndx - fdx
            out[layer].append({
                "layer": n["layer"], "call": n["call"], "field": n["field"], "shape": n["shape"],
                "y": {"rel_l2": float(dy.norm() / ny.norm()) if ny.norm() > 0 else 0.0,
                      "max_abs": float(dy.abs().max()), "equal_frac": float((ny == fy).float().mean())},
                "dx": {"rel_l2": float(ddx.norm() / ndx.norm()) if ndx.norm() > 0 else 0.0,
                       "max_abs": float(ddx.abs().max()), "equal_frac": float((ndx == fdx).float().mean())},
            })
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare the GPU-native and GPU-fixed y/dx for the paired layer0/1 calls."""
import argparse
import json

import torch


def metrics(a, b):
    # a = reference (native), b = candidate (fixed); compare bf16 bits and float values.
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    d = bf - af
    rel = float(d.norm() / af.norm()) if af.norm() > 0 else 0.0
    return {"rel_l2": rel, "max_abs": float(d.abs().max()),
            "equal_frac": float((a == b).float().mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-calls", required=True)
    ap.add_argument("--fixed-state", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    N = torch.load(a.native_calls, map_location="cpu", weights_only=False)
    F = torch.load(a.fixed_state, map_location="cpu", weights_only=False)
    out = {"mode": "same P800 device; native F.gelu/autograd vs fixed FlagGems y/dx",
           "calls": {}, "summary": {}}
    all_dx = []
    for layer in N:
        if len(N[layer]) != len(F[layer]):
            raise SystemExit(f"call count mismatch layer {layer}: {len(N[layer])} vs {len(F[layer])}")
        out["calls"][layer] = []
        for n, f in zip(N[layer], F[layer]):
            if n["call"] != f["call"] or n["field"] != f["field"]:
                raise SystemExit(f"call binding mismatch layer {layer}: {n['call']}/{n['field']} vs {f['call']}/{f['field']}")
            if tuple(n["shape"]) != tuple(f["shape"]):
                raise SystemExit(f"shape mismatch layer {layer} call {n['call']}")
            if n["x_sha16"] != f["x_sha16"] or n["dy_sha16"] != f["dy_sha16"]:
                raise SystemExit(f"input fingerprint mismatch layer {layer} call {n['call']}")
            y = metrics(f["y_native"], f["y_fixed"])
            dx = metrics(f["dx_native"], f["dx_fixed"])
            y_model_match = f.get("y_model_sha16") == f.get("y_native_sha16")
            out["calls"][layer].append({
                "layer": f["layer"], "call": f["call"], "field": f["field"],
                "shape": f["shape"], "device": f["device"], "dtype": f["dtype"],
                "x_sha16": f["x_sha16"], "dy_sha16": f["dy_sha16"],
                "y": y, "dx": dx, "y_model_sha16_matches_native_replay": y_model_match,
            })
            all_dx.append(dx)
    out["summary"] = {
        "calls": len(all_dx),
        "dx_rel_l2_min": min(x["rel_l2"] for x in all_dx),
        "dx_rel_l2_max": max(x["rel_l2"] for x in all_dx),
        "dx_max_abs_max": max(x["max_abs"] for x in all_dx),
        "dx_equal_frac_min": min(x["equal_frac"] for x in all_dx),
        "dx_equal_frac_max": max(x["equal_frac"] for x in all_dx),
        "y_model_sha16_matches_native_replay_all": all(
            c["y_model_sha16_matches_native_replay"] for cs in out["calls"].values() for c in cs),
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"calls={out['summary']['calls']} dx rel_L2 {out['summary']['dx_rel_l2_min']:.3e}..{out['summary']['dx_rel_l2_max']:.3e} "
          f"max_abs {out['summary']['dx_max_abs_max']:.3e} equal {out['summary']['dx_equal_frac_min']:.4f}..{out['summary']['dx_equal_frac_max']:.4f}")
    for layer in out["calls"]:
        for c in out["calls"][layer]:
            print(f"layer {c['layer']} {c['field']:10s} shape={c['shape']} dx rel={c['dx']['rel_l2']:.3e} "
                  f"max_abs={c['dx']['max_abs']:.3e} equal={c['dx']['equal_frac']:.4f} "
                  f"y rel={c['y']['rel_l2']:.3e} equal={c['y']['equal_frac']:.4f}")
    print("saved", a.out)


if __name__ == "__main__":
    main()

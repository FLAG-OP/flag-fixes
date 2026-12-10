#!/usr/bin/env python3
"""Compare same-tree step-0 native vs fixed GELU states."""
import argparse
import json
import math

import torch


def rel(a, b):
    d = a - b
    den = b.norm().item()
    zero_ref_nonzero = den == 0 and a.norm().item() > 0
    return ((d.norm().item() / den if den > 0 else 0.0), d.abs().max().item(),
            (a == b).float().mean().item(), zero_ref_nonzero)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--fixed", required=True)
    ap.add_argument("--native-json", required=True)
    ap.add_argument("--fixed-json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    N = torch.load(a.native, map_location="cpu", weights_only=False)
    F = torch.load(a.fixed, map_location="cpu", weights_only=False)
    nj, fj = json.load(open(a.native_json)), json.load(open(a.fixed_json))
    out = {"mode": "same FlagScale tree / same initial state / same batches / same RNG / FAST off / fused AdamW off",
           "input_fingerprint": nj["input_fingerprint"], "initial_param_sha16": nj["initial_param_sha16"],
           "loss": {"native": nj["loss"], "fixed": fj["loss"], "abs": round(abs(fj["loss"] - nj["loss"]), 6),
                    "rel": round(abs(fj["loss"] - nj["loss"]) / abs(nj["loss"]), 6)},
           "grad_norm_preclip": {"native": nj["grad_norm_preclip"], "fixed": fj["grad_norm_preclip"],
                                "rel": round(abs(fj["grad_norm_preclip"] - nj["grad_norm_preclip"]) / nj["grad_norm_preclip"], 6)},
           "logits": [], "grad": {}, "param_delta": {}, "optimizer_fused": fj["optimizer_impl"]["fused"],
           "consistency_errors": [], "zero_ref_nonzero": 0}
    if len(N["logits"]) != len(F["logits"]):
        out["consistency_errors"].append(f"logits call count {len(N['logits'])} vs {len(F['logits'])}")
    for i, (ln, lf) in enumerate(zip(N["logits"], F["logits"])):
        r, m, eq, z = rel(lf.reshape(-1), ln.reshape(-1))
        out["zero_ref_nonzero"] += int(z)
        out["logits"].append({"micro": i, "rel_l2": round(r, 8), "max_abs": round(m, 8), "equal_frac": round(eq, 6)})
    for key, label in (("grads", "grad"), ("param_delta", "param_delta")):
        ng, fg = N[key], F[key]
        nv, fv = [], []
        rows = []
        missing = sorted(set(ng) ^ set(fg))
        if missing:
            out["consistency_errors"].append(f"{label} key mismatch: {missing[:5]} (n={len(missing)})")
        for name in ng:
            if name not in fg:
                continue
            if tuple(ng[name].shape) != tuple(fg[name].shape):
                out["consistency_errors"].append(f"{label}[{name}] shape {tuple(ng[name].shape)} vs {tuple(fg[name].shape)}")
                continue
            x = ng[name].reshape(-1); y = fg[name].reshape(-1)
            r, m, eq, z = rel(y, x)
            out["zero_ref_nonzero"] += int(z)
            rows.append({"name": name, "rel_l2": round(r, 8), "max_abs": round(m, 8), "equal_frac": round(eq, 6)})
            nv.append(x); fv.append(y)
        alln = torch.cat(nv); allf = torch.cat(fv)
        r, m, eq, z = rel(allf, alln)
        out[label] = {"tensor_count": len(rows), "rel_l2": round(r, 8), "max_abs": round(m, 8),
                      "equal_frac": round(eq, 6), "zero_ref_nonzero": out["zero_ref_nonzero"],
                      "top": sorted(rows, key=lambda z: z["rel_l2"], reverse=True)[:10]}
        if label == "grad":
            out[label]["grad_norm_relative_magnitude_diff"] = out["grad_norm_preclip"]["rel"]
            out[label]["full_vector_relative_l2"] = round(r, 8)
        else:
            out[label]["long_term_param_delta_relative_l2"] = round(r, 8)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("loss", "grad_norm_preclip", "logits", "grad", "param_delta",
                                         "optimizer_fused", "consistency_errors")}, indent=1)[:6000])
    if out["consistency_errors"]:
        print("CONSISTENCY ERRORS", out["consistency_errors"])
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

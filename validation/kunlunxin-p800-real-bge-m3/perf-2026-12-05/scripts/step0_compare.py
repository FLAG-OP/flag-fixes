#!/usr/bin/env python3
"""Compare same-tree step-0 native vs fixed GELU states."""
import argparse
import json
import math

import torch


def rel(a, b):
    d = a - b
    den = b.norm().item()
    return (d.norm().item() / den if den > 0 else 0.0), d.abs().max().item(), (a == b).float().mean().item()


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
           "logits": [], "grad": {}, "param_delta": {}, "optimizer_fused": fj["optimizer_impl"]["fused"]}
    for i, (ln, lf) in enumerate(zip(N["logits"], F["logits"])):
        r, m, eq = rel(lf.reshape(-1), ln.reshape(-1))
        out["logits"].append({"micro": i, "rel_l2": round(r, 8), "max_abs": round(m, 8), "equal_frac": round(eq, 6)})
    for key, label in (("grads", "grad"), ("param_delta", "param_delta")):
        ng, fg = N[key], F[key]
        nv, fv = [], []
        rows = []
        for name in ng:
            if name not in fg:
                continue
            x = ng[name].reshape(-1); y = fg[name].reshape(-1)
            r, m, eq = rel(y, x)
            rows.append({"name": name, "rel_l2": round(r, 8), "max_abs": round(m, 8), "equal_frac": round(eq, 6)})
            nv.append(x); fv.append(y)
        alln = torch.cat(nv); allf = torch.cat(fv)
        r, m, eq = rel(allf, alln)
        out[label] = {"tensor_count": len(rows), "rel_l2": round(r, 8), "max_abs": round(m, 8),
                      "equal_frac": round(eq, 6), "top": sorted(rows, key=lambda z: z["rel_l2"], reverse=True)[:10]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("loss", "grad_norm_preclip", "logits", "grad", "param_delta", "optimizer_fused")}, indent=1)[:6000])


if __name__ == "__main__":
    main()

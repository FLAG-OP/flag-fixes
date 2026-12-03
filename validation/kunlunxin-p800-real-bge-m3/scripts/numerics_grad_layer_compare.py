#!/usr/bin/env python3
"""Group fixed-step parameter-gradient differences by encoder layer.

Reads one `batch_*.pt` from the native fixed-step run and the same batch from a candidate, computes
the per-tensor relative L2 difference against native (native norm as denominator), and reports the
first layer with a non-zero difference and the worst tensor per layer.  CPU only; the `batch_*.pt`
files are the raw tensors that stay in the run directory.

    python3 numerics_grad_layer_compare.py --ref fixed/native/batch_023.pt \
        --tgt fixed/gemm/batch_023.pt --out fixed/native_vs_gemm_grad_layers.json
"""
from __future__ import annotations

import argparse
import json
import re

import torch


def layer_of(name: str) -> int:
    match = re.match(r"backbone\.encoder\.layer\.(\d+)\.", name)
    if match:
        return int(match.group(1))
    if name.startswith("backbone.embeddings"):
        return -1
    return 99


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True); ap.add_argument("--tgt", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = torch.load(a.ref, map_location="cpu", weights_only=False, mmap=True)
    tgt = torch.load(a.tgt, map_location="cpu", weights_only=False, mmap=True)
    if ref["meta"]["index"] != tgt["meta"]["index"]:
        raise SystemExit("batch indices differ")
    if ref["meta"]["fingerprint"] != tgt["meta"]["fingerprint"]:
        raise SystemExit("input fingerprints differ")
    rows = []
    for name, g in ref["grads_pre"].items():
        h = tgt["grads_pre"].get(name)
        if g is None or h is None:
            rows.append({"name": name, "layer": layer_of(name), "missing": True})
            continue
        x, y = g.double().flatten(), h.double().flatten()
        nx = float(x.norm())
        rel = float((x - y).norm()) / nx if nx > 0 else None
        rows.append({"name": name, "layer": layer_of(name), "l2_rel": rel,
                     "max_abs": float((x - y).abs().max()), "ref_norm": nx})
    layers = {}
    for r in rows:
        if r.get("l2_rel") is None:
            continue
        cur = layers.setdefault(r["layer"], {"l2_rel_max": 0.0, "tensor": None, "tensors": 0})
        cur["tensors"] += 1
        if r["l2_rel"] > cur["l2_rel_max"]:
            cur["l2_rel_max"], cur["tensor"] = r["l2_rel"], r["name"]
    first_nonzero = min((L for L, v in layers.items() if v["l2_rel_max"] > 0), default=None)
    first_above = {str(th): min((L for L, v in layers.items() if v["l2_rel_max"] > th), default=None)
                   for th in (1e-4, 1e-3, 1e-2)}
    top = sorted((r for r in rows if r.get("l2_rel") is not None), key=lambda r: r["l2_rel"], reverse=True)[:10]
    out = {"ref": ref["meta"]["label"], "tgt": tgt["meta"]["label"], "batch": ref["meta"]["index"],
           "first_layer_nonzero": first_nonzero, "first_layer_above": first_above,
           "layers": {str(k): v for k, v in sorted(layers.items())},
           "top_tensors": [{"name": r["name"], "layer": r["layer"], "l2_rel": r["l2_rel"], "max_abs": r["max_abs"]} for r in top],
           "missing": [r["name"] for r in rows if r.get("missing")]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{out['ref']} vs {out['tgt']} batch {out['batch']}: first non-zero layer {first_nonzero}, "
          f"above {first_above}; worst {top[0]['name']} {top[0]['l2_rel']:.6e}" if top else "no gradients")
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

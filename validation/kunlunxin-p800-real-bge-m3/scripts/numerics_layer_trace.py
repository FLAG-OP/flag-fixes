#!/usr/bin/env python3
"""Per-layer forward trace for issue #9 precision localization.

Runs the same selected micro-batch (same seed, same tokenized input) through the trainer's own
embedding path, captures every encoder layer's output with forward hooks, and compares two
configurations layer by layer.  This locates the first layer where a candidate departs from native
before gradients have a chance to mix the error.

    python3 numerics_layer_trace.py trace --label native --batch-index 23 --out DIR \
        --flagscale-root /workspace/FlagScale-stock
    python3 numerics_layer_trace.py compare --ref DIR/native/layers.pt --tgt DIR/gelu/layers.pt \
        --out DIR/native_vs_gelu.json

The trace files are large (one activation tensor per layer) and stay in the run directory; the
comparison JSON is small enough to archive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def digest(t: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def first_tensor(value):
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)) and value and torch.is_tensor(value[0]):
        return value[0]
    if isinstance(value, dict):
        for key in ("last_hidden_state", "hidden_states", "pooler_output"):
            if key in value and torch.is_tensor(value[key]):
                return value[key]
        for v in value.values():
            if torch.is_tensor(v):
                return v
    return None


def trace(a) -> int:
    from bge_numerics_common import batch_fingerprint, build, env_snapshot, forward_with_capture, setup, source_hashes
    from flagscale.train.train_retrieval import autocast_context

    dev, platform, gems_enabled = setup(a.flagscale_root, "cuda", a.flaggems_include, a.seed)
    B = build(a.conf, dev)
    cfg, model = B["cfg"], B["model"]
    temperature = float(cfg.temperature)
    dtype_name = str(cfg.model.get("torch_dtype", "bf16"))

    # Same loader and same index as numerics_fixed_step.py (build() seeds the loader with 42).
    stream = iter(B["loaders"][0])
    batch = None
    for i in range(a.batch_index + 1):
        batch = next(stream)
    fp = batch_fingerprint(model, {k: list(v) for k, v in batch.items()})

    selected = []
    if a.modules == "attn":
        wanted = ["backbone.embeddings", "backbone.encoder.layer.0",
                  "backbone.encoder.layer.0.attention.self",
                  "backbone.encoder.layer.0.attention.self.query",
                  "backbone.encoder.layer.0.attention.self.key",
                  "backbone.encoder.layer.0.attention.self.value",
                  "backbone.encoder.layer.0.attention.output",
                  "backbone.encoder.layer.0.attention.output.dense",
                  "backbone.encoder.layer.0.attention.output.LayerNorm",
                  "backbone.encoder.layer.0.intermediate",
                  "backbone.encoder.layer.0.intermediate.dense",
                  "backbone.encoder.layer.0.intermediate.intermediate_act_fn",
                  "backbone.encoder.layer.0.output",
                  "backbone.encoder.layer.0.output.dense",
                  "backbone.encoder.layer.0.output.LayerNorm"]
        by_name = dict(model.named_modules())
        selected = [(name, by_name[name]) for name in wanted if name in by_name]
        if len(selected) != len(wanted):
            print(f"FAILED: found {len(selected)}/{len(wanted)} attention modules", file=sys.stderr)
            return 2
    elif a.modules == "layer0":
        wanted = ["backbone.embeddings", "backbone.encoder.layer.0",
                  "backbone.encoder.layer.0.attention", "backbone.encoder.layer.0.attention.output",
                  "backbone.encoder.layer.0.intermediate", "backbone.encoder.layer.0.intermediate.dense",
                  "backbone.encoder.layer.0.intermediate.intermediate_act_fn",
                  "backbone.encoder.layer.0.output"]
        by_name = dict(model.named_modules())
        selected = [(name, by_name[name]) for name in wanted if name in by_name]
        if len(selected) != len(wanted):
            print(f"FAILED: found {len(selected)}/{len(wanted)} layer-0 modules", file=sys.stderr)
            return 2
    else:
        for name, module in model.named_modules():
            if name == "backbone.embeddings" or re.fullmatch(r"backbone\.encoder\.layer\.\d+", name):
                selected.append((name, module))
        if len(selected) != 25:
            print(f"FAILED: found {len(selected)} layer modules, expected embeddings + 24 encoder layers", file=sys.stderr)
            return 2
        selected.sort(key=lambda x: (x[0] != "backbone.embeddings", int(x[0].rsplit(".", 1)[-1]) if x[0] != "backbone.embeddings" else -1))
    captured: dict[str, list] = {name: [] for name, _ in selected}

    def hook(name):
        def _hook(_module, _inputs, output):
            tensor = first_tensor(output)
            if tensor is not None:
                captured[name].append(tensor.detach().to("cpu", copy=True))
        return _hook

    handles = [module.register_forward_hook(hook(name)) for name, module in selected]
    try:
        torch.manual_seed(a.seed * 1000 + a.batch_index)
        torch.cuda.synchronize(); t0 = time.time()
        with autocast_context(dev, dtype_name):
            cap = forward_with_capture(model, batch, dev, temperature)
        torch.cuda.synchronize(); wall = time.time() - t0
    finally:
        for h in handles:
            h.remove()

    counts = {name: len(v) for name, v in captured.items()}
    n_calls = len(cap["negative_keys"]) + 2
    bad = {name: n for name, n in counts.items() if n != n_calls}
    if bad:
        print(f"FAILED: hooks fired {n_calls} times expected, got {bad}", file=sys.stderr)
        return 2
    names = [name for name, _ in selected]
    layers_by_call = [[captured[name][call] for name in names] for call in range(n_calls)]
    fields = ["anchor", "positive", *cap["negative_keys"]]
    # Submodule shapes legitimately differ (hidden 1024 vs intermediate 4096); comparison is by
    # module name, not by position, so no within-call shape equality is required.
    os.makedirs(os.path.join(a.out, a.label), exist_ok=True)
    path = os.path.join(a.out, a.label, "layers.pt")
    torch.save({"label": a.label, "batch_index": a.batch_index, "fingerprint": fp,
                "names": names, "layers": layers_by_call[0], "layers_by_call": layers_by_call,
                "fields": fields, "anchors": cap["anchors"].detach().float().cpu(),
                "env_snapshot": env_snapshot(), "source_hashes": source_hashes(a.flagscale_root, a.flaggems_root),
                "gems_enabled": bool(gems_enabled), "wall_ms": round(wall * 1000, 1)}, path)
    summary = {"label": a.label, "batch_index": a.batch_index, "fingerprint": fp,
               "gems_enabled": bool(gems_enabled), "wall_ms": round(wall * 1000, 1), "fields": fields,
               "calls": [{"call": c, "field": fields[c], "layers": [
                   {"name": n, "shape": list(t.shape), "dtype": str(t.dtype), "sha16": digest(t),
                    "norm": float(t.float().norm()), "max_abs": float(t.float().abs().max()),
                    "nonfinite": int((~torch.isfinite(t.float())).sum())}
                   for n, t in zip(names, layers_by_call[c])]} for c in range(n_calls)]}
    json.dump(summary, open(os.path.join(a.out, a.label, "summary.json"), "w"), indent=1)
    print(f"{a.label}: batch {a.batch_index} {n_calls} fields {fields} {names[0]}..{names[-1]} wall {wall:.2f}s -> {path} ({os.path.getsize(path) / 2**20:.0f} MiB)", flush=True)
    return 0


def diff_pair(ref: torch.Tensor, tgt: torch.Tensor) -> dict:
    x = ref.detach().to(torch.float64).flatten()
    y = tgt.detach().to(torch.float64).flatten()
    if x.shape != y.shape:
        return {"shape_mismatch": True, "ref_shape": list(ref.shape), "tgt_shape": list(tgt.shape)}
    nf_ref = int((~torch.isfinite(x)).sum())
    nf_tgt = int((~torch.isfinite(y)).sum())
    if nf_ref or nf_tgt:
        return {"nonfinite_ref": nf_ref, "nonfinite_tgt": nf_tgt, "nonfinite": nf_ref + nf_tgt,
                "l2_rel": None, "max_abs": None, "cosine": None, "ref_norm": None}
    d = x - y
    nx, ny = float(x.norm()), float(y.norm())
    return {"l2_rel": float(d.norm()) / nx if nx > 0 else None, "max_abs": float(d.abs().max()) if d.numel() else 0.0,
            "ref_norm": nx, "tgt_norm": ny, "diff_norm": float(d.norm()),
            "cosine": float((x * y).sum()) / (nx * ny) if nx > 0 and ny > 0 else None,
            "nonfinite": 0}


def compare(a) -> int:
    ref = torch.load(a.ref, map_location="cpu", weights_only=False, mmap=True)
    tgt = torch.load(a.tgt, map_location="cpu", weights_only=False, mmap=True)
    if ref["batch_index"] != tgt["batch_index"]:
        print(f"FAILED: batch indices differ {ref['batch_index']} vs {tgt['batch_index']}", file=sys.stderr)
        return 2
    if ref["fingerprint"] != tgt["fingerprint"]:
        print("FAILED: input fingerprints differ", file=sys.stderr)
        return 2
    if ref["names"] != tgt["names"]:
        print("FAILED: layer names/order differ", file=sys.stderr)
        return 2
    ref_calls = ref.get("layers_by_call") or [ref["layers"]]
    tgt_calls = tgt.get("layers_by_call") or [tgt["layers"]]
    ref_fields = ref.get("fields") or ["anchor"]
    n_calls = min(len(ref_calls), len(tgt_calls), len(ref_fields))
    calls = list(range(n_calls)) if a.call is None else [a.call]
    thresholds = [1e-4, 1e-3, 1e-2]
    out_calls = []
    for c in calls:
        if c < 0 or c >= n_calls:
            print(f"FAILED: call {c} out of range (0..{n_calls - 1})", file=sys.stderr)
            return 2
        rows = [{"name": name, **diff_pair(x, y)} for name, x, y in zip(ref["names"], ref_calls[c], tgt_calls[c])]
        first = {str(th): next((r["name"] for r in rows if r["l2_rel"] is not None and r["l2_rel"] > th), None)
                 for th in thresholds}
        out_calls.append({"call": c, "field": ref_fields[c], "first_layer_above": first, "layers": rows})
    anchor = diff_pair(ref["anchors"], tgt["anchors"])
    out = {"ref": ref["label"], "tgt": tgt["label"], "batch_index": ref["batch_index"],
           "fingerprint": ref["fingerprint"], "calls": out_calls, "anchors": anchor}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{ref['label']} vs {tgt['label']} batch {ref['batch_index']}")
    for entry in out_calls:
        print(f" field {entry['call']} ({entry['field']}):")
        for r in entry["layers"]:
            if r["name"] == "backbone.embeddings" or (r["l2_rel"] is not None and (r["l2_rel"] > 1e-4 or r["name"].endswith(".0"))):
                rel = "None" if r["l2_rel"] is None else f"{r['l2_rel']:.6e}"
                print(f"   {r['name']:<32} l2_rel {rel:<12} max_abs {r['max_abs']}")
        for th, name in entry["first_layer_above"].items():
            print(f"   first layer > {th}: {name}")
    print(f"  anchors l2_rel {anchor['l2_rel']:.6e} max_abs {anchor['max_abs']}")
    print(f"saved {a.out}", flush=True)
    ok = all(r.get("nonfinite", 0) == 0 for e in out_calls for r in e["layers"]) and anchor.get("nonfinite", 0) == 0
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--label", required=True); t.add_argument("--out", required=True)
    t.add_argument("--batch-index", type=int, default=23)
    t.add_argument("--modules", choices=["layers", "layer0", "attn"], default="layers",
                   help="layers = embeddings + 24 layer outputs; layer0 = layer-0 submodules")
    t.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    t.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    t.add_argument("--flaggems-root", default=None)
    t.add_argument("--flaggems-include", default=None)
    t.add_argument("--seed", type=int, default=42)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True); c.add_argument("--tgt", required=True); c.add_argument("--out", required=True)
    c.add_argument("--call", type=int, default=None, help="compare only this field call (default: all)")
    a = ap.parse_args()
    return trace(a) if a.mode == "trace" else compare(a)


if __name__ == "__main__":
    raise SystemExit(main())

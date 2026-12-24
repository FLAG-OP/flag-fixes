#!/usr/bin/env python3
"""Pair layer0/1 GELU calls (micro0, field, call index) and replay both
native and fixed implementations on the same P800 device.

The native capture stores the actual model's x/y/dy on CPU.  The replay stage
loads the same x/dy, asserts device/dtype/fingerprints, and computes native and
fixed y/dx on GPU.  No native-vs-fixed comparison is done on CPU.
"""
import argparse
import hashlib
import json
import os

import torch
import torch.nn.functional as F


FIELDS = ["anchor", "positive", "negative_1", "negative_2", "negative_3"]


def digest(t):
    h = hashlib.sha256()
    h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["native", "fixed"], required=True)
    ap.add_argument("--initial", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--tree", default="/workspace/FlagScale")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    if a.mode == "native":
        from bge_numerics_common import build, setup, forward_with_capture, source_hashes
        from flagscale.train.train_retrieval import autocast_context

        dev, _p, _g = setup(a.tree, "cuda", None, 42)
        init = torch.load(a.initial, map_location="cpu", weights_only=False)
        B = build("/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml", dev)
        cfg, model, named = B["cfg"], B["model"], B["named"]
        for n, p in named:
            p.data.copy_(init["state_dict"][n].to(device=dev, dtype=p.dtype))
        torch.set_rng_state(init["rng_cpu"]); torch.cuda.set_rng_state_all(init["rng_cuda"])
        model.train()
        layers = {i: model.get_submodule(f"backbone.encoder.layer.{i}.intermediate.intermediate_act_fn") for i in (0, 1)}
        cap = {i: {"x": [], "y_model": [], "field": [], "dy": []} for i in layers}
        handles = []
        for i, mod in layers.items():
            def make(i):
                def fwd(_m, inp, out):
                    idx = len(cap[i]["x"])
                    cap[i]["x"].append(inp[0].detach().cpu())
                    cap[i]["y_model"].append(out.detach().cpu())
                    cap[i]["field"].append(FIELDS[idx] if idx < len(FIELDS) else f"call{idx}")
                    # Bind dy to this exact output tensor/call, not by shape.
                    def hook(g, idx=idx):
                        cap[i]["dy"].append((idx, g.detach().cpu()))
                    out.register_hook(hook)
                return fwd
            handles.append(mod.register_forward_hook(make(i)))
        batch = init["batches"][0]
        with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
            out = forward_with_capture(model, batch, dev, float(cfg.temperature))
        out["loss"].backward()
        for h in handles: h.remove()

        calls = {}
        for i in (0, 1):
            xs, ys, fields = cap[i]["x"], cap[i]["y_model"], cap[i]["field"]
            dy_by_idx = dict(cap[i]["dy"])
            if len(xs) != len(FIELDS) or set(dy_by_idx) != set(range(len(xs))):
                raise SystemExit(f"layer {i}: forward {len(xs)} calls, backward indices {sorted(dy_by_idx)}")
            calls[str(i)] = []
            for ci, (x, y, field) in enumerate(zip(xs, ys, fields)):
                dy = dy_by_idx[ci]
                if tuple(x.shape) != tuple(dy.shape):
                    raise SystemExit(f"layer {i} call {ci}: x {tuple(x.shape)} vs dy {tuple(dy.shape)}")
                calls[str(i)].append({
                    "layer": i, "call": ci, "field": field, "shape": list(x.shape),
                    "x": x.to(torch.bfloat16).contiguous(), "y_model": y.to(torch.bfloat16).contiguous(),
                    "dy": dy.to(torch.bfloat16).contiguous(),
                    "x_sha16": digest(x), "y_model_sha16": digest(y), "dy_sha16": digest(dy),
                })
        meta = {"mode": "native", "device": str(dev), "dtype": "bf16", "tree": a.tree,
                "source_hashes": source_hashes(a.tree, None), "loss": float(out["loss"].detach()),
                "calls": {k: [{kk: v[kk] for kk in ("layer", "call", "field", "shape",
                                                     "x_sha16", "y_model_sha16", "dy_sha16")}
                               for v in vs] for k, vs in calls.items()}}
        json.dump(meta, open(a.out, "w"), indent=1)
        torch.save(calls, a.save)
        print(f"saved {a.out}: {sum(len(v) for v in calls.values())} calls loss={meta['loss']}", flush=True)
        return

    # fixed replay: same captured x/dy; compute BOTH native and fixed on GPU.
    import flag_gems
    calls = torch.load(a.initial, map_location="cpu", weights_only=False)
    out = {"mode": "fixed", "device": "cuda", "dtype": "bf16",
           "native_replay": "F.gelu / autograd.grad on the same P800 x/dy",
           "fixed_replay": "flag_gems.gelu / flag_gems.gelu_backward on the same P800 x/dy",
           "calls": {}}
    state = {}
    for layer, cs in calls.items():
        out["calls"][layer] = []
        state[layer] = []
        for c in cs:
            x = c["x"].to(device="cuda", dtype=torch.bfloat16).contiguous()
            dy = c["dy"].to(device="cuda", dtype=torch.bfloat16).contiguous()
            if x.device.type != "cuda" or x.dtype != torch.bfloat16:
                raise SystemExit(f"layer {layer} call {c['call']}: x {x.device}/{x.dtype}")
            if dy.device.type != "cuda" or dy.dtype != torch.bfloat16:
                raise SystemExit(f"layer {layer} call {c['call']}: dy {dy.device}/{dy.dtype}")
            if digest(x) != c["x_sha16"]:
                raise SystemExit(f"layer {layer} call {c['call']}: x fingerprint changed")
            if digest(dy) != c["dy_sha16"]:
                raise SystemExit(f"layer {layer} call {c['call']}: dy fingerprint changed")

            xg = x.detach().clone().requires_grad_(True)
            y_native = F.gelu(xg)
            dx_native, = torch.autograd.grad(y_native, xg, dy)
            y_fixed = flag_gems.gelu(x)
            dx_fixed = flag_gems.gelu_backward(dy, x)
            for name, t in (("y_native", y_native), ("y_fixed", y_fixed),
                            ("dx_native", dx_native), ("dx_fixed", dx_fixed)):
                if t.device.type != "cuda" or t.dtype != torch.bfloat16:
                    raise SystemExit(f"layer {layer} call {c['call']}: {name} {t.device}/{t.dtype}")

            rec = {"layer": c["layer"], "call": c["call"], "field": c["field"], "shape": c["shape"],
                   "x_sha16": c["x_sha16"], "dy_sha16": c["dy_sha16"],
                   "y_model_sha16": c["y_model_sha16"],
                   "y_native": y_native.detach().cpu(), "y_fixed": y_fixed.detach().cpu(),
                   "dx_native": dx_native.detach().cpu(), "dx_fixed": dx_fixed.detach().cpu(),
                   "y_native_sha16": digest(y_native), "y_fixed_sha16": digest(y_fixed),
                   "dx_native_sha16": digest(dx_native), "dx_fixed_sha16": digest(dx_fixed),
                   "device": str(x.device), "dtype": str(x.dtype)}
            out["calls"][layer].append({k: rec[k] for k in ("layer", "call", "field", "shape",
                                                            "x_sha16", "dy_sha16", "y_model_sha16",
                                                            "y_native_sha16", "y_fixed_sha16",
                                                            "dx_native_sha16", "dx_fixed_sha16",
                                                            "device", "dtype")})
            state[layer].append(rec)
    json.dump(out, open(a.out, "w"), indent=1)
    torch.save(state, a.save)
    print(f"saved {a.out}", flush=True)


if __name__ == "__main__":
    main()

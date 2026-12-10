#!/usr/bin/env python3
"""Pair layer0/1 GELU calls (micro0, fields, call index) and replay fixed."""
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


def rel(a, b):
    d = a - b
    den = b.norm().item()
    return (d.norm().item() / den if den > 0 else 0.0), d.abs().max().item(), (a == b).float().mean().item()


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
        cap = {i: {"x": [], "y": [], "dy": []} for i in layers}
        handles = []
        for i, mod in layers.items():
            def make(i):
                def fwd(_m, inp, out):
                    cap[i]["x"].append(inp[0].detach().cpu())
                    cap[i]["y"].append(out.detach().cpu())
                def bwd(_m, _gi, go):
                    cap[i]["dy"].append(go[0].detach().cpu())
                return fwd, bwd
            f, b = make(i)
            handles.append(mod.register_forward_hook(f))
            handles.append(mod.register_full_backward_hook(b))
        batch = init["batches"][0]
        with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
            out = forward_with_capture(model, batch, dev, float(cfg.temperature))
        out["loss"].backward()
        for h in handles: h.remove()
        calls = {}
        for i in (0, 1):
            xs, ys, dys = cap[i]["x"], cap[i]["y"], cap[i]["dy"]
            pairs = []
            used = set()
            for ci, x in enumerate(xs):
                for j, dy in enumerate(dys):
                    if j in used or tuple(x.shape) != tuple(dy.shape):
                        continue
                    pairs.append((i, ci, FIELDS[ci] if ci < len(FIELDS) else f"call{ci}", x, ys[ci], dy))
                    used.add(j); break
            calls[str(i)] = []
            for i_, ci, field, x, y, dy in pairs:
                xf = x.to(torch.bfloat16).contiguous(); dyf = dy.to(torch.bfloat16).contiguous()
                xg = xf.clone().requires_grad_(True)
                yn = F.gelu(xg)
                dx, = torch.autograd.grad(yn, xg, dyf)
                calls[str(i)].append({"layer": i_, "call": ci, "field": field, "shape": list(x.shape),
                                      "x": xf, "y": y, "dy": dyf, "dx_native": dx.detach(),
                                      "x_sha16": digest(x), "y_sha16": digest(y), "dy_sha16": digest(dy),
                                      "dx_sha16": digest(dx)})
        meta = {"mode": "native", "device": str(dev), "dtype": "bf16", "tree": a.tree,
                "source_hashes": source_hashes(a.tree, None), "loss": float(out["loss"].detach()),
                "calls": {k: [{kk: v[kk] for kk in ("layer","call","field","shape","x_sha16","y_sha16","dy_sha16","dx_sha16")} for v in vs] for k, vs in calls.items()}}
        json.dump(meta, open(a.out, "w"), indent=1)
        torch.save(calls, a.save)
        print(f"saved {a.out}: {sum(len(v) for v in calls.values())} calls loss={meta['loss']}", flush=True)
        return

    # fixed replay: same x/dy, only implementation switched
    import flag_gems
    calls = torch.load(a.initial, map_location="cpu", weights_only=False)
    out = {"mode": "fixed", "device": "cuda", "dtype": "bf16", "calls": {}, "compare": {}}
    state = {}
    for layer, cs in calls.items():
        out["calls"][layer] = []
        state[layer] = []
        for c in cs:
            x = c["x"].to(device="cuda", dtype=torch.bfloat16).contiguous()
            dy = c["dy"].to(device="cuda", dtype=torch.bfloat16).contiguous()
            y = flag_gems.gelu(x)
            dx = flag_gems.gelu_backward(dy, x)
            out["calls"][layer].append({"layer": c["layer"], "call": c["call"], "field": c["field"],
                                        "shape": c["shape"], "y_fixed_norm": float(y.norm()),
                                        "dx_fixed_norm": float(dx.norm()), "y_sha16": digest(y),
                                        "dx_sha16": digest(dx)})
            state[layer].append({"y": y.detach().float().cpu(), "dx": dx.detach().float().cpu()})
    json.dump(out, open(a.out, "w"), indent=1)
    torch.save(state, a.save)
    print(f"saved {a.out}", flush=True)


if __name__ == "__main__":
    main()

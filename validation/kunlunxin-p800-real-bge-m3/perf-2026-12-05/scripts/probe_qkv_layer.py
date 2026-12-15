#!/usr/bin/env python3
"""One-layer Q/K/V cast semantics: native vs independent pre-cast vs shared pre-cast.

Captures the real layer-0 attention input, Q/K/V outputs and upstream gradients
from one micro-batch, then replays the three variants with fixed input, weights,
upstream grads and RNG.
"""
import argparse
import json

import torch


def rel(a, b):
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    d = bf - af
    den = af.norm()
    return {"rel_l2": float(d.norm() / den) if den > 0 else 0.0,
            "max_abs": float(d.abs().max()),
            "equal_frac": float((a == b).float().mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial", default="/workspace/evidence/results-clean/step0-same-tree-2026-12-10/initial.pt")
    ap.add_argument("--tree", default="/workspace/FlagScale")
    ap.add_argument("--out", default="/workspace/evidence/results-clean/qkv-layer-2026-12-15/summary.json")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    import os
    import sys
    tree = os.path.abspath(a.tree)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if tree not in sys.path:
        sys.path.insert(0, tree)
    import flagscale
    fs_file = os.path.abspath(flagscale.__file__)
    if not fs_file.startswith(tree + os.sep):
        raise SystemExit(f"flagscale imported from {fs_file}, expected under {tree}")
    from bge_numerics_common import build, setup, forward_with_capture
    from flagscale.train.train_retrieval import autocast_context

    dev, _p, _g = setup(tree, "cuda", None, 42)
    init = torch.load(a.initial, map_location="cpu", weights_only=False)
    conf = os.path.abspath(a.config or os.path.join(tree, "examples/retrieval/conf/train/bge_m3.yaml"))
    B = build(conf, dev)
    cfg, model, named = B["cfg"], B["model"], B["named"]
    for n, p in named:
        p.data.copy_(init["state_dict"][n].to(device=dev, dtype=p.dtype))
    torch.set_rng_state(init["rng_cpu"]); torch.cuda.set_rng_state_all(init["rng_cuda"])
    model.train()
    attn = model.get_submodule("backbone.encoder.layer.0.attention.self")
    mods = {n: getattr(attn, n) for n in ("query", "key", "value")}
    cap = {"h": {}, "out": {}, "grad": {}}
    handles = [attn.register_forward_pre_hook(
        lambda m, inp: cap["h"].__setitem__(tuple(inp[0].shape), inp[0].detach()))]
    for n, m in mods.items():
        handles.append(m.register_forward_hook(
            lambda m, i, o, n=n: cap["out"].__setitem__((n, tuple(o.shape)), o.detach())))
        handles.append(m.register_full_backward_hook(
            lambda m, gi, go, n=n: cap["grad"].__setitem__((n, tuple(go[0].shape)), go[0].detach())))
    batch = init["batches"][0]
    with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
        out = forward_with_capture(model, batch, dev, float(cfg.temperature))
    out["loss"].backward()
    for h in handles:
        h.remove()

    shape = (10, 12, 1024)  # first field (anchor); all five field shapes are distinct
    h0 = cap["h"][shape]
    g = {n: cap["grad"][(n, shape)] for n in mods}
    model_out = {n: cap["out"][(n, shape)] for n in mods}
    native = {}
    indep = {}
    shared = {}

    def run(native_mode):
        h = h0.clone().requires_grad_(True)
        if native_mode == "native":
            hq = hk = hv = h
        elif native_mode == "independent":
            hq = h.to(torch.bfloat16); hk = h.to(torch.bfloat16); hv = h.to(torch.bfloat16)
        else:
            hq = hk = hv = h.to(torch.bfloat16)
        q = mods["query"](hq); k = mods["key"](hk); v = mods["value"](hv)
        gh, gwq, gwk, gwv = torch.autograd.grad(
            [q, k, v],
            [h, mods["query"].weight, mods["key"].weight, mods["value"].weight],
            [g["query"], g["key"], g["value"]],
            retain_graph=False,
        )
        return {"q": q.detach(), "k": k.detach(), "v": v.detach(), "gh": gh.detach(),
                "gwq": gwq.detach(), "gwk": gwk.detach(), "gwv": gwv.detach()}

    with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
        native = run("native")
        indep = run("independent")
        shared = run("shared")

    def compare(x, y, key):
        return rel(x[key], y[key])

    summary = {
        "input_dtype": str(h0.dtype), "input_shape": list(h0.shape),
        "upstream_grad_dtype": str(g["query"].dtype),
        "native_replay_vs_captured": {n: rel(native[n], model_out[{"q": "query", "k": "key", "v": "value"}[n]])
                                      for n in ("q", "k", "v")},
        "native_vs_independent": {
            "q": compare(native, indep, "q"), "k": compare(native, indep, "k"),
            "v": compare(native, indep, "v"), "input_grad": compare(native, indep, "gh"),
            "wq_grad": compare(native, indep, "gwq"), "wk_grad": compare(native, indep, "gwk"),
            "wv_grad": compare(native, indep, "gwv"),
        },
        "native_vs_shared": {
            "q": compare(native, shared, "q"), "k": compare(native, shared, "k"),
            "v": compare(native, shared, "v"), "input_grad": compare(native, shared, "gh"),
            "wq_grad": compare(native, shared, "gwq"), "wk_grad": compare(native, shared, "gwk"),
            "wv_grad": compare(native, shared, "gwv"),
        },
        "independent_vs_shared": {
            "q": compare(indep, shared, "q"), "k": compare(indep, shared, "k"),
            "v": compare(indep, shared, "v"), "input_grad": compare(indep, shared, "gh"),
            "wq_grad": compare(indep, shared, "gwq"), "wk_grad": compare(indep, shared, "gwk"),
            "wv_grad": compare(indep, shared, "gwv"),
        },
        "conclusion": "If native_vs_independent forward already differs, the Linear entry/dtype path is the cause; if independent_vs_shared forward is identical and only grads differ, the shared cast node changes branch gradient accumulation."
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1)[:6000])
    print("saved", a.out)


if __name__ == "__main__":
    main()

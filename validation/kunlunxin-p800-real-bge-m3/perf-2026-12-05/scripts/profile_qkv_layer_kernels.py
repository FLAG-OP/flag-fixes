#!/usr/bin/env python3
"""Profile single-layer Q/K/V native vs independent/shared pre-cast kernels."""
import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CAST_RE = re.compile(r"cast_te|cluster_cast", re.I)
TRANSPOSE_RE = re.compile(r"transpose", re.I)
COPY_RE = re.compile(r"copy_|_copy", re.I)
BROADCAST_RE = re.compile(r"broadcast", re.I)


def rows_from(prof):
    rows = []
    for e in prof.key_averages():
        dev = float(getattr(e, "self_device_time_total", 0) or 0)
        if dev <= 0:
            dev = float(getattr(e, "self_cuda_time_total", 0) or 0)
        if dev <= 0:
            continue
        rows.append({"name": e.key, "calls": e.count, "device_us": round(dev, 1)})
    rows.sort(key=lambda r: r["device_us"], reverse=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial", default="/workspace/evidence/results-clean/step0-same-tree-2026-12-10/initial.pt")
    ap.add_argument("--out", default="/workspace/evidence/results-clean/qkv-layer-2026-12-15/kernels.json")
    ap.add_argument("--tree", default="/workspace/FlagScale")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    tree = os.path.abspath(a.tree)
    if tree not in sys.path:
        sys.path.insert(0, tree)
    import flagscale
    fs_file = os.path.abspath(flagscale.__file__)
    if not fs_file.startswith(tree + os.sep):
        raise SystemExit(f"flagscale imported from {fs_file}, expected under {tree}")
    from bge_numerics_common import build, setup, forward_with_capture
    from flagscale.train.train_retrieval import autocast_context
    from torch.profiler import profile, ProfilerActivity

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
    cap = {"h": {}, "grad": {}}
    handles = [attn.register_forward_pre_hook(lambda m, inp: cap["h"].__setitem__(tuple(inp[0].shape), inp[0].detach()))]
    for n, m in mods.items():
        handles.append(m.register_full_backward_hook(
            lambda m, gi, go, n=n: cap["grad"].__setitem__((n, tuple(go[0].shape)), go[0].detach())))
    batch = init["batches"][0]
    with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
        out = forward_with_capture(model, batch, dev, float(cfg.temperature))
    out["loss"].backward()
    for h in handles:
        h.remove()
    shape = (10, 492, 1024)
    h0 = cap["h"][shape]
    g = {n: cap["grad"][(n, shape)] for n in mods}

    def run(mode, backward=True):
        h = h0.clone().requires_grad_(True)
        if mode == "native":
            hq = hk = hv = h
        elif mode == "independent":
            hq = h.to(torch.bfloat16); hk = h.to(torch.bfloat16); hv = h.to(torch.bfloat16)
        else:
            hq = hk = hv = h.to(torch.bfloat16)
        q = mods["query"](hq); k = mods["key"](hk); v = mods["value"](hv)
        if backward:
            torch.autograd.grad([q, k, v],
                                [h, mods["query"].weight, mods["key"].weight, mods["value"].weight],
                                [g["query"], g["key"], g["value"]])

    results = {"shape": list(shape)}
    for mode in ("native", "independent", "shared"):
        for stage, backward in (("forward", False), ("fwd_bwd", True)):
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True) as prof:
                with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
                    run(mode, backward=backward)
                torch.cuda.synchronize()
            rows = rows_from(prof)
            cast_rows = [r for r in rows if CAST_RE.search(r["name"])]
            trans_rows = [r for r in rows if TRANSPOSE_RE.search(r["name"])]
            copy_rows = [r for r in rows if COPY_RE.search(r["name"])]
            bcast_rows = [r for r in rows if BROADCAST_RE.search(r["name"])]
            key_rows = cast_rows + trans_rows + copy_rows
            results[f"{mode}_{stage}"] = {
                "device_us_total": round(sum(r["device_us"] for r in rows), 1),
                "kernel_calls": sum(r["calls"] for r in rows),
                "cast_calls": sum(r["calls"] for r in cast_rows),
                "cast_us": round(sum(r["device_us"] for r in cast_rows), 1),
                "transpose_calls": sum(r["calls"] for r in trans_rows),
                "transpose_us": round(sum(r["device_us"] for r in trans_rows), 1),
                "broadcast_calls": sum(r["calls"] for r in bcast_rows),
                "broadcast_us": round(sum(r["device_us"] for r in bcast_rows), 1),
                "layout_rows": key_rows[:30],
                "broadcast_rows": bcast_rows[:20],
            }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    for key in ("native_forward", "native_fwd_bwd", "independent_forward", "independent_fwd_bwd", "shared_forward", "shared_fwd_bwd"):
        r = results[key]
        trans = [x for x in r["layout_rows"] if "transpose_021" in x["name"]]
        print(key, "total_us", r["device_us_total"], "calls", r["kernel_calls"],
              "transpose_calls", sum(x["calls"] for x in trans), "transpose_us", sum(x["device_us"] for x in trans),
              "cast", r["cast_calls"], r["cast_us"], "broadcast", r["broadcast_calls"], r["broadcast_us"])
    print("saved", a.out)


if __name__ == "__main__":
    main()

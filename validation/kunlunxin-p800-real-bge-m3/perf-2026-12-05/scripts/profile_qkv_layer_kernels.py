#!/usr/bin/env python3
"""Profile single-layer Q/K/V native vs independent/shared pre-cast kernels."""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, "/workspace/evidence")
sys.path.insert(0, "/tmp/opencode/perf-pr/validation/kunlunxin-p800-real-bge-m3/perf-2026-12-05/scripts")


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
    a = ap.parse_args()
    from bge_numerics_common import build, setup, forward_with_capture
    from flagscale.train.train_retrieval import autocast_context
    from torch.profiler import profile, ProfilerActivity

    dev, _p, _g = setup("/workspace/FlagScale", "cuda", None, 42)
    init = torch.load(a.initial, map_location="cpu", weights_only=False)
    B = build("/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml", dev)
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

    def run(mode):
        h = h0.clone().requires_grad_(True)
        if mode == "native":
            hq = hk = hv = h
        elif mode == "independent":
            hq = h.to(torch.bfloat16); hk = h.to(torch.bfloat16); hv = h.to(torch.bfloat16)
        else:
            hq = hk = hv = h.to(torch.bfloat16)
        q = mods["query"](hq); k = mods["key"](hk); v = mods["value"](hv)
        torch.autograd.grad([q, k, v],
                            [h, mods["query"].weight, mods["key"].weight, mods["value"].weight],
                            [g["query"], g["key"], g["value"]])

    results = {"shape": list(shape)}
    for mode in ("native", "independent", "shared"):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True) as prof:
            with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
                run(mode)
            torch.cuda.synchronize()
        rows = rows_from(prof)
        key_rows = [r for r in rows if any(k in r["name"].lower() for k in ("cast", "transpose", "copy"))]
        results[mode] = {
            "device_us_total": round(sum(r["device_us"] for r in rows), 1),
            "kernel_calls": sum(r["calls"] for r in rows),
            "layout_rows": key_rows[:30],
        }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    for mode in ("native", "independent", "shared"):
        r = results[mode]
        print(mode, "total_us", r["device_us_total"], "calls", r["kernel_calls"])
        for row in r["layout_rows"][:8]:
            print("  ", row["calls"], row["device_us"], row["name"][:120])
    print("saved", a.out)


if __name__ == "__main__":
    main()

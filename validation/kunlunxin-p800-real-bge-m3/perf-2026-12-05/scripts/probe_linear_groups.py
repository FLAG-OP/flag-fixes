#!/usr/bin/env python3
"""Profile one call of layer-0 linear groups with their captured real inputs."""
import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


CAST_RE = re.compile(r"cast_te|cluster_cast", re.I)
BROADCAST_RE = re.compile(r"broadcast", re.I)
TRANSPOSE_RE = re.compile(r"transpose", re.I)
COPY_RE = re.compile(r"copy_|_copy", re.I)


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
    ap.add_argument("--tree", default="/workspace/FlagScale")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="/workspace/evidence/results-clean/layout-trace-2026-12-15/linear_groups.json")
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

    groups = {
        "qkv": ("backbone.encoder.layer.0.attention.self", ("query", "key", "value")),
        "attn_out": ("backbone.encoder.layer.0.attention.output", ("dense",)),
        "ffn": ("backbone.encoder.layer.0", ("intermediate.dense", "output.dense")),
    }
    dev, _p, _g = setup(tree, "cuda", None, 42)
    init = torch.load(a.initial, map_location="cpu", weights_only=False)
    conf = os.path.abspath(a.config or os.path.join(tree, "examples/retrieval/conf/train/bge_m3.yaml"))
    B = build(conf, dev)
    cfg, model, named = B["cfg"], B["model"], B["named"]
    for n, p in named:
        p.data.copy_(init["state_dict"][n].to(device=dev, dtype=p.dtype))
    torch.set_rng_state(init["rng_cpu"]); torch.cuda.set_rng_state_all(init["rng_cuda"])
    model.train()
    mods = {}
    for g, (prefix, names) in groups.items():
        for n in names:
            path = f"{prefix}.{n}" if prefix.endswith("attention.self") else f"{prefix}.{n}"
            mods[f"{g}:{n}"] = model.get_submodule(path)
    cap = {}
    handles = []
    for k, m in mods.items():
        def pre(_m, inp, k=k):
            cap.setdefault(k, {})[tuple(inp[0].shape)] = inp[0].detach()
        handles.append(m.register_forward_pre_hook(pre))
    batch = init["batches"][0]
    with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
        out = forward_with_capture(model, batch, dev, float(cfg.temperature))
    out["loss"].backward()
    for h in handles:
        h.remove()

    results = {"groups": {}}
    for k, m in mods.items():
        shape = max(cap[k], key=lambda s: torch.tensor(s).prod().item())
        x = cap[k][shape]
        with torch.no_grad():
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True) as prof:
                with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
                    m(x)
                torch.cuda.synchronize()
        rows = rows_from(prof)
        trans = [r for r in rows if TRANSPOSE_RE.search(r["name"])]
        cast = [r for r in rows if CAST_RE.search(r["name"])]
        broadcast = [r for r in rows if BROADCAST_RE.search(r["name"])]
        results["groups"][k] = {
            "input_shape": list(x.shape), "input_dtype": str(x.dtype),
            "device_us_total": round(sum(r["device_us"] for r in rows), 1),
            "kernel_calls": sum(r["calls"] for r in rows),
            "transpose_calls": sum(r["calls"] for r in trans),
            "transpose_us": round(sum(r["device_us"] for r in trans), 1),
            "cast_calls": sum(r["calls"] for r in cast),
            "cast_us": round(sum(r["device_us"] for r in cast), 1),
            "broadcast_calls": sum(r["calls"] for r in broadcast),
            "broadcast_us": round(sum(r["device_us"] for r in broadcast), 1),
            "rows": rows[:12],
        }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    for k, v in results["groups"].items():
        print(k, v["input_dtype"], v["input_shape"], "calls", v["kernel_calls"],
              "transpose", v["transpose_calls"], v["transpose_us"], "cast", v["cast_calls"], v["cast_us"],
              "broadcast", v["broadcast_calls"], v["broadcast_us"])
    print("saved", a.out)


if __name__ == "__main__":
    main()

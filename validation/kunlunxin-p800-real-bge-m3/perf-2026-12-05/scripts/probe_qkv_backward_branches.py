#!/usr/bin/env python3
"""Profile native Q/K/V backward branches: dX-only, dW-only, both (short/long)."""
import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CAST_RE = re.compile(r"cast_te|cluster_cast", re.I)
TRANSPOSE_RE = re.compile(r"transpose", re.I)
GEMM_RE = re.compile(r"fc_bf|gemm|xblas", re.I)


def rows_from(prof):
    rows = []
    for e in prof.key_averages(group_by_input_shape=True):
        dev = float(getattr(e, "self_device_time_total", 0) or 0)
        if dev <= 0:
            dev = float(getattr(e, "self_cuda_time_total", 0) or 0)
        if dev <= 0:
            continue
        rows.append({"name": e.key, "calls": e.count, "device_us": round(dev, 1),
                     "input_shapes": str(getattr(e, "input_shapes", ""))})
    rows.sort(key=lambda r: r["device_us"], reverse=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial", default="/workspace/evidence/results-clean/step0-same-tree-2026-12-10/initial.pt")
    ap.add_argument("--tree", default="/workspace/FlagScale")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="/workspace/evidence/results-clean/qkv-layer-2026-12-15/backward_branches.json")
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
    query = attn.query
    cap = {"h": {}, "gq": {}}
    handles = [attn.register_forward_pre_hook(lambda m, inp: cap["h"].__setitem__(tuple(inp[0].shape), inp[0].detach()))]
    handles.append(query.register_full_backward_hook(
        lambda m, gi, go: cap["gq"].__setitem__(tuple(go[0].shape), go[0].detach())))
    batch = init["batches"][0]
    with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
        out = forward_with_capture(model, batch, dev, float(cfg.temperature))
    out["loss"].backward()
    for h in handles:
        h.remove()

    results = {"shapes": {}, "note": "backward only; forward graph built outside profiler"}
    for shape in ((10, 12, 1024), (10, 492, 1024)):
        h0 = cap["h"][shape]
        gq = cap["gq"][shape]
        shape_res = {"h_dtype": str(h0.dtype), "h_stride": list(h0.stride()),
                     "gq_dtype": str(gq.dtype), "gq_stride": list(gq.stride()),
                     "weight_dtype": str(query.weight.dtype),
                     "weight_shape": list(query.weight.shape),
                     "weight_stride": list(query.weight.stride()), "modes": {}}
        for mode in ("dX", "dW", "both"):
            h = h0.detach().clone().requires_grad_(True)
            with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
                q = query(h)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                         acc_events=True, record_shapes=True) as prof:
                with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
                    if mode == "dX":
                        grads = torch.autograd.grad(q, [h], [gq])
                    elif mode == "dW":
                        grads = torch.autograd.grad(q, [query.weight], [gq])
                    else:
                        grads = torch.autograd.grad(q, [h, query.weight], [gq])
                torch.cuda.synchronize()
            rows = rows_from(prof)
            trans = [r for r in rows if "transpose_021" in r["name"]]
            cast = [r for r in rows if CAST_RE.search(r["name"])]
            gemm = [r for r in rows if GEMM_RE.search(r["name"])]
            shape_res["modes"][mode] = {
                "grad_norms": [round(float(g.float().norm()), 6) for g in grads],
                "device_us_total": round(sum(r["device_us"] for r in rows), 1),
                "kernel_calls": sum(r["calls"] for r in rows),
                "transpose_calls": sum(r["calls"] for r in trans),
                "transpose_us": round(sum(r["device_us"] for r in trans), 1),
                "cast_calls": sum(r["calls"] for r in cast),
                "cast_us": round(sum(r["device_us"] for r in cast), 1),
                "gemm_rows": gemm[:5],
                "rows": rows[:15],
            }
        results["shapes"][str(shape)] = shape_res

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    for shape, v in results["shapes"].items():
        print("shape", shape, "h", v["h_dtype"], "w", v["weight_dtype"], v["weight_shape"])
        for mode, r in v["modes"].items():
            print(" ", mode, "total_us", r["device_us_total"], "calls", r["kernel_calls"],
                  "transpose", r["transpose_calls"], r["transpose_us"],
                  "cast", r["cast_calls"], r["cast_us"], "norms", r["grad_norms"])
    print("saved", a.out)


if __name__ == "__main__":
    main()

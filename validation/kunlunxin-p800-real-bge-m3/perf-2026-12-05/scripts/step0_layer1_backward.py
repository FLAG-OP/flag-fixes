#!/usr/bin/env python3
"""Capture layer-1 forward output and backward gradients for step0 native/fixed."""
import argparse
import json
import os

import torch


def rel(a, b):
    d = a - b
    den = b.norm().item()
    return (d.norm().item() / den if den > 0 else 0.0), d.abs().max().item(), (a == b).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--mode", choices=["native", "fixed"], required=True)
    ap.add_argument("--tree", default="/workspace/FlagScale")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bge_numerics_common import build, setup, forward_with_capture
    from flagscale.train.train_retrieval import autocast_context

    include = "gelu,gelu_backward" if a.mode == "fixed" else None
    dev, _platform, gems = setup(a.tree, "cuda", include, 42)
    init = torch.load(a.initial, map_location="cpu", weights_only=False)
    B = build("/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml", dev)
    cfg, model, named = B["cfg"], B["model"], B["named"]
    for n, p in named:
        p.data.copy_(init["state_dict"][n].to(device=dev, dtype=p.dtype))
    torch.set_rng_state(init["rng_cpu"])
    torch.cuda.set_rng_state_all(init["rng_cuda"])
    model.train()
    layer = model.get_submodule("backbone.encoder.layer.1")
    captured = {}

    def fwd(_m, _inp, out):
        captured["output"] = (out[0] if isinstance(out, (tuple, list)) else out).detach().float().cpu()

    def bwd(_m, grad_input, grad_output):
        gi = grad_input[0] if isinstance(grad_input, (tuple, list)) else grad_input
        go = grad_output[0] if isinstance(grad_output, (tuple, list)) else grad_output
        captured["grad_input"] = gi.detach().float().cpu() if gi is not None else None
        captured["grad_output"] = go.detach().float().cpu() if go is not None else None

    h1 = layer.register_forward_hook(fwd)
    h2 = layer.register_full_backward_hook(bwd)
    batch = init["batches"][0]
    with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
        cap = forward_with_capture(model, batch, dev, float(cfg.temperature))
    cap["loss"].backward()
    h1.remove(); h2.remove()
    out = {"mode": a.mode, "device": str(dev), "gems": bool(gems), "loss": float(cap["loss"].detach()),
           "layer": "backbone.encoder.layer.1", "shapes": {k: list(v.shape) for k, v in captured.items() if v is not None}}
    json.dump(out, open(a.out, "w"), indent=1)
    torch.save(captured, a.save)
    print("saved", a.out, out, flush=True)


if __name__ == "__main__":
    main()

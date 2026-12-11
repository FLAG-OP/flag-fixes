#!/usr/bin/env python3
"""Layer-output trace for the same-tree step0 GELU single-variable test."""
import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["native", "fixed"], required=True)
    ap.add_argument("--tree", default="/workspace/FlagScale")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bge_numerics_common import build, setup
    from flagscale.train.losses.retrieval import embedding_batch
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
    batch = init["batches"][0]
    fields = ["anchor", "positive", "negative_1", "negative_2", "negative_3"]
    layers = {"embeddings": model.backbone.embeddings}
    for i in range(24):
        layers[f"layer{i}"] = model.get_submodule(f"backbone.encoder.layer.{i}")
    captured, current = {}, None

    def make_hook(name):
        def hook(_m, _inp, out):
            current[name] = (out[0] if isinstance(out, (tuple, list)) else out).detach().float().cpu()
        return hook

    handles = [mod.register_forward_hook(make_hook(name)) for name, mod in layers.items()]
    out = {"mode": a.mode, "device": str(dev), "gems": bool(gems), "fields": {}}
    dtype_name = str(cfg.model.get("torch_dtype", "bf16"))
    temperature = float(cfg.temperature)
    with torch.no_grad():
        for field in fields:
            current = {}
            with autocast_context(dev, dtype_name):
                embedding_batch(model, batch[field], dev)
            out["fields"][field] = dict(current)
            print(f"{a.mode} {field}: captured {len(current)} layers", flush=True)
    for h in handles:
        h.remove()
    torch.save(out, a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()

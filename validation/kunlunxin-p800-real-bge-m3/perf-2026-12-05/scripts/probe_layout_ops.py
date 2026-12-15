#!/usr/bin/env python3
"""Trace aten transpose/copy/cast ops with shapes/strides and Python stack sites."""
import argparse
import traceback
from collections import Counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class LayoutTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.rows = Counter()
        self.samples = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if any(k in name for k in ("transpose", "to_copy", "copy_", "contiguous", "cast", "clone")):
            stack = [f for f in traceback.extract_stack(limit=40)
                     if "probe_layout_ops.py" not in f.filename and "_python_dispatch.py" not in f.filename]
            site = tuple((f.name, f.lineno, f.filename.split("/")[-1]) for f in stack[-4:])
            tensors = []
            def visit(v):
                if isinstance(v, torch.Tensor):
                    tensors.append(v)
                elif isinstance(v, (list, tuple)):
                    for x in v:
                        visit(x)
            visit(args)
            for v in (kwargs or {}).values():
                visit(v)
            desc = []
            for t in tensors[:3]:
                desc.append((tuple(t.shape), str(t.dtype), tuple(t.stride())))
            key = (name, site, tuple(desc))
            self.rows[key] += 1
            if key not in self.samples:
                self.samples[key] = "".join(traceback.format_list(stack[-4:]))
        return func(*args, **(kwargs or {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial", default="/workspace/evidence/results-clean/step0-same-tree-2026-12-10/initial.pt")
    ap.add_argument("--tree", default="/workspace/FlagScale")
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
    batch = init["batches"][0]
    trace = LayoutTrace()
    with trace:
        with autocast_context(dev, str(cfg.model.get("torch_dtype", "bf16"))):
            out = forward_with_capture(model, batch, dev, float(cfg.temperature))
        out["loss"].backward()
    rows = trace.rows.most_common(40)
    for key, count in rows:
        name, site, desc = key
        print(f"count={count} op={name} site={site} desc={desc}")
    print("--- top samples ---")
    for key, count in rows[:8]:
        print(f"=== count={count} op={key[0]} site={key[1]} ===")
        print(trace.samples[key])


if __name__ == "__main__":
    main()

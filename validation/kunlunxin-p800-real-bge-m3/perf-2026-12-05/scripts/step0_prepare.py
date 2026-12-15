#!/usr/bin/env python3
"""Prepare a fixed step-0 state for the same-tree GELU single-variable test."""
import argparse
import hashlib
import json
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tree", default="/workspace/FlagScale")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    import sys
    tree = os.path.abspath(a.tree)
    if tree not in sys.path:
        sys.path.insert(0, tree)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import flagscale
    fs_file = os.path.abspath(flagscale.__file__)
    if not fs_file.startswith(tree + os.sep):
        raise SystemExit(f"flagscale imported from {fs_file}, expected under {tree}")
    from bge_numerics_common import build, setup

    conf = os.path.abspath(a.config or os.path.join(tree, "examples/retrieval/conf/train/bge_m3.yaml"))
    if not os.path.exists(conf):
        raise SystemExit(f"config not found: {conf}")
    dev, _platform, _gems = setup(tree, "cuda", None, a.seed)
    B = build(conf, dev)
    cfg, model, processor, named, optimizer = B["cfg"], B["model"], B["processor"], B["named"], B["optimizer"]
    accum = int(cfg.gradient_accumulation_steps)
    stream = iter(B["loaders"][0])
    batches = [next(stream) for _ in range(accum)]
    fp = hashlib.sha256()
    for b in batches:
        fp.update(json.dumps({k: list(v) for k, v in sorted(b.items())}, ensure_ascii=False).encode())
    state = {n: p.detach().cpu() for n, p in named}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({
        "state_dict": state,
        "batches": batches,
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all(),
        "seed": a.seed,
        "input_fingerprint": fp.hexdigest()[:16],
        "initial_param_sha16": hashlib.sha256(b"".join(
            p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes() for _, p in named
        )).hexdigest()[:16],
        "tree": tree,
        "config": conf,
        "flagscale_file": fs_file,
        "accum": accum,
        "optimizer_impl": {"fused": bool(optimizer.param_groups[0].get("fused", False))},
    }, a.out)
    print(f"saved {a.out} input={fp.hexdigest()[:16]} batches={len(batches)} params={len(state)}", flush=True)


if __name__ == "__main__":
    main()

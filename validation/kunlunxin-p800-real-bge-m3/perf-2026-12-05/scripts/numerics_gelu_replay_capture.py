#!/usr/bin/env python3
"""Capture step-130 GELU layer inputs / upstream grads from the native trajectory.

Trains the native BGE-M3 blocks for 130 optimizer steps (so the model is at the
review's step-129 state), then runs the actual step-130 forward/backward with
forward/backward hooks on selected GELUActivation layers.  For one actual field
call per layer (the largest padded call, normally negative_3), save x, dy and
the native GELU backward dx.  The FlagGems replay loads the same x/dy and only
switches the backward implementation.
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--layers", default="6,10,11")
    ap.add_argument("--steps", type=int, default=130)
    ap.add_argument("--capture-step", type=int, default=130)
    ap.add_argument("--select", choices=["largest", "smallest"], default="largest")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bge_numerics_common import build, setup

    dev, platform, gems_enabled = setup(a.flagscale_root, "cuda", None, 42)
    B = build("/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml", dev)
    cfg, model, processor, named, optimizer = B["cfg"], B["model"], B["processor"], B["named"], B["optimizer"]
    trainable = [p for _, p in named]
    from flagscale.train.losses.retrieval import loss_for_batch
    from flagscale.train.train_retrieval import autocast_context, build_lr_scheduler

    task, temperature = str(cfg.task), float(cfg.temperature)
    accum, dtype_name = int(cfg.gradient_accumulation_steps), str(cfg.model.get("torch_dtype", "bf16"))
    max_grad_norm = float(cfg.optimizer.get("max_grad_norm", 0) or 0)
    lr_scheduler, _warmup, _ = build_lr_scheduler(
        cfg.optimizer, optimizer, total_steps=cfg.optimizer.get("lr_decay_steps") or None
    )
    stream = iter(B["loaders"][0])

    for step in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            batch = next(stream)
            with autocast_context(dev, dtype_name):
                loss = loss_for_batch(model, processor, task, batch, dev, temperature)
            (loss / accum).backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()
        if step % 20 == 0:
            print(f"trained step {step} lr={optimizer.param_groups[0]['lr']:.3e}", flush=True)

    # --- step 130: actual forward/backward with hooks on selected GELU layers ---
    layers = [int(x) for x in a.layers.split(",") if x]
    mods = {i: model.get_submodule(f"backbone.encoder.layer.{i}.intermediate.intermediate_act_fn") for i in layers}
    captures = {i: {"x": [], "dy": []} for i in layers}
    handles = []

    def make_hooks(i):
        def fwd(_m, inp, _out):
            captures[i]["x"].append(inp[0].detach().cpu())

        def bwd(_m, _gi, go):
            captures[i]["dy"].append(go[0].detach().cpu())

        return fwd, bwd

    for i, mod in mods.items():
        f, b = make_hooks(i)
        handles.append(mod.register_forward_hook(f))
        handles.append(mod.register_full_backward_hook(b))

    optimizer.zero_grad(set_to_none=True)
    micro_losses = []
    for _ in range(accum):
        batch = next(stream)
        with autocast_context(dev, dtype_name):
            loss = loss_for_batch(model, processor, task, batch, dev, temperature)
        (loss / accum).backward()
        micro_losses.append(float(loss.detach()))
    for h in handles:
        h.remove()

    out = {"step": a.capture_step, "seed": 42, "layers": {}, "micro_losses": [round(v, 6) for v in micro_losses],
           "step_loss_mean": round(sum(micro_losses) / len(micro_losses), 6),
           "note": "same native step-129 state; actual step-130 forward/backward; select the largest padded call per layer",
           "flagscale_root": a.flagscale_root, "gems_enabled": bool(gems_enabled)}
    for i in layers:
        xs = captures[i]["x"]
        dys = captures[i]["dy"]
        # pair by shape; duplicate shapes are disambiguated by order
        pairs = []
        used = set()
        for x in xs:
            for j, dy in enumerate(dys):
                if j in used:
                    continue
                if tuple(x.shape) == tuple(dy.shape):
                    pairs.append((x, dy))
                    used.add(j)
                    break
        if not pairs:
            raise RuntimeError(f"no x/dy shape pair for layer {i}: x={[tuple(t.shape) for t in xs]} dy={[tuple(t.shape) for t in dys]}")
        # largest padded call = hard negative_3 in the trainer's field order
        chooser = max if a.select == "largest" else min
        x, dy = chooser(pairs, key=lambda p: p[0].numel())
        xf = x.float().contiguous().requires_grad_(True)
        dyf = dy.float().contiguous()
        y = F.gelu(xf, approximate="none")
        dx, = torch.autograd.grad(y, xf, dyf)
        out["layers"][str(i)] = {
            "shape": list(x.shape), "numel": int(x.numel()), "field_call": "largest padded call (negative_3)",
            "x": x.contiguous(), "dy": dyf, "dx_native": dx.detach().contiguous(),
        }
        print(f"layer {i}: shape={tuple(x.shape)} numel={x.numel()} |dy|={dyf.norm():.4f} |dx_native|={dx.norm():.4f}", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(out, a.out)
    meta = {k: {kk: vv for kk, vv in v.items() if kk not in ("x", "dy", "dx_native")}
            for k, v in out["layers"].items()}
    json.dump({"step": a.capture_step, "seed": 42, "micro_losses": out["micro_losses"],
               "step_loss_mean": out["step_loss_mean"], "layers": meta},
              open(a.out + ".json", "w"), indent=1)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()

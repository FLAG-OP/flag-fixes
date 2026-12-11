#!/usr/bin/env python3
"""One FSDP2 step capture for 3-card same-input native vs final-combo.

Runs the real BGE-M3 FSDP2 path on the requested cards and records, per rank:
input fingerprint, micro-batch losses, global grad norm, parameter update norm,
optimizer implementation, and a few per-parameter stats.  No large tensors.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys

import torch


def digest(t):
    h = hashlib.sha256()
    h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--max-samples", type=int, default=80)
    a = ap.parse_args()

    sys.path.insert(0, a.flagscale_root)
    os.environ.setdefault("FLAGSCALE_DEVICE", "cuda")
    from omegaconf import OmegaConf
    from flagscale.train.datasets.retrieval import build_split_loaders
    from flagscale.train.losses.retrieval import loss_for_batch
    from flagscale.train.train_retrieval import build_optimizer, autocast_context, init_distributed
    from flagscale.train.utils import parallel as parallel_utils
    from flagscale.models.retrieval import build_retrieval_model

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    _r, _w, dev, platform = init_distributed(OmegaConf.create({"device_type": "cuda"}))
    if a.flaggems_include:
        from flagscale.train.utils.flaggems import enable_flaggems
        enable_flaggems(OmegaConf.create({"use_flaggems": True,
                                          "flaggems_include": [x for x in a.flaggems_include.split(",") if x],
                                          "flaggems_required": True}), dev, platform)

    cfg = OmegaConf.load(a.flagscale_root + "/examples/retrieval/conf/train/bge_m3.yaml")
    OmegaConf.set_struct(cfg.data, False)
    cfg.data.max_samples = a.max_samples
    task = str(cfg.task)
    torch.manual_seed(42)
    model, processor = build_retrieval_model(str(cfg.model.model_type), cfg.model, torch.device("cpu"))
    model.train()
    compute_dtype = torch.bfloat16
    model = parallel_utils.apply_fsdp2(
        model, device_type=dev.type, world_size=max(world, 1),
        compute_dtype=compute_dtype, reduce_dtype=compute_dtype,
        log=lambda m: print(f"[fsdp2] {m}", flush=True))
    master_dtype = {"fp32": torch.float32}.get(os.environ.get("MASTER_DTYPE", "bf16"), torch.bfloat16)
    model.to(device=dev, dtype=master_dtype)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(cfg.optimizer, trainable, allow_adafactor=False)
    loaders = build_split_loaders(task, cfg.data, int(cfg.batch_size), pin_memory=True, seed=42)
    stream = iter(loaders[0])
    accum = int(cfg.gradient_accumulation_steps)
    dtype_name = str(cfg.model.get("torch_dtype", "bf16"))

    fp = hashlib.sha256()
    micro = []
    micro_losses = []
    optimizer.zero_grad(set_to_none=True)
    for _ in range(accum):
        batch = next(stream)
        micro.append(batch)
        fp.update(json.dumps({k: list(v) for k, v in sorted(batch.items())}, ensure_ascii=False).encode())
        with autocast_context(dev, dtype_name):
            loss = loss_for_batch(model, processor, task, batch, dev, float(cfg.temperature))
        (loss / accum).backward()
        micro_losses.append(float(loss.detach()))
    grad_rows = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = local(p.grad).float()
        if g.numel() == 0:
            grad_rows.append({"name": name, "norm": 0.0, "max_abs": 0.0,
                              "sha16": digest(g), "numel": 0, "slice": []})
            continue
        grad_rows.append({"name": name, "norm": round(float(g.norm()), 8),
                          "max_abs": round(float(g.abs().max()), 8),
                          "sha16": digest(g), "numel": int(g.numel()),
                          "slice": [round(float(v), 8) for v in g.reshape(-1)[:256].cpu()]})
    if float(cfg.optimizer.get("max_grad_norm", 0) or 0) > 0:
        torch.nn.utils.clip_grad_norm_(trainable, float(cfg.optimizer.max_grad_norm))
    pre = {name: local(p).detach().float().clone() for name, p in model.named_parameters() if p.requires_grad}
    optimizer.step()
    param_rows = []
    for name, p in model.named_parameters():
        if name not in pre:
            continue
        after = local(p).detach().float()
        delta = after - pre[name]
        if delta.numel() == 0:
            param_rows.append({"name": name, "pre_norm": 0.0, "post_norm": 0.0,
                               "delta_norm": 0.0, "delta_max_abs": 0.0,
                               "changed": 0, "numel": 0})
            continue
        param_rows.append({"name": name, "pre_norm": round(float(pre[name].norm()), 8),
                           "post_norm": round(float(after.norm()), 8),
                           "delta_norm": round(float(delta.norm()), 8),
                           "delta_max_abs": round(float(delta.abs().max()), 8),
                           "changed": int((delta != 0).sum()), "numel": int(delta.numel()),
                           "slice": [round(float(v), 8) for v in delta.reshape(-1)[:256].cpu()]})
    out = {
        "label": a.label, "rank": rank, "world": world, "cards": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "input_fingerprint": fp.hexdigest()[:16],
        "micro_losses": [round(v, 6) for v in micro_losses],
        "step_loss_mean": round(statistics.fmean(micro_losses), 6),
        "optimizer_impl": {"type": type(optimizer).__name__,
                           "fused": bool(optimizer.param_groups[0].get("fused", False)),
                           "foreach": str(optimizer.param_groups[0].get("foreach", "default"))},
        "grad_sampling": "pre-clip; fixed first-256-element slice per local shard",
        "grad_global": {"sum_norm": round(sum(r["norm"] ** 2 for r in grad_rows) ** 0.5, 8),
                        "max_abs": max((r["max_abs"] for r in grad_rows), default=0.0),
                        "tensors": len(grad_rows)},
        "param_global": {"pre_norm": round(sum(r["pre_norm"] ** 2 for r in param_rows) ** 0.5, 8),
                         "post_norm": round(sum(r["post_norm"] ** 2 for r in param_rows) ** 0.5, 8),
                         "delta_norm": round(sum(r["delta_norm"] ** 2 for r in param_rows) ** 0.5, 8),
                         "changed": sum(r["changed"] for r in param_rows),
                         "tensors": len(param_rows)},
        "grad_rows": grad_rows,
        "param_rows": param_rows,
    }
    if a.out.endswith(".json"):
        out_path = a.out
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    else:
        os.makedirs(a.out, exist_ok=True)
        out_path = os.path.join(a.out, f"rank{rank}.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"saved {out_path} rank={rank} loss={out['step_loss_mean']} grad={out['grad_global']['sum_norm']} "
          f"update={out['param_global']['delta_norm']} fused={out['optimizer_impl']['fused']} fp={out['input_fingerprint']}", flush=True)


if __name__ == "__main__":
    main()

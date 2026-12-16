#!/usr/bin/env python3
"""Short phase-level trace on the real trainer loop (evidence only, no source changes).

Wraps module functions in-process to measure per optimizer step:
  data fetch, tokenization/forward CPU, move_features / H2D calls, backward CPU,
  loss-window add/flush (including window-end CPU sync), clip, optimizer step,
  final device synchronize wait, and wall time.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bge_numerics_common import build, optimizer_impl, setup, source_hashes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=45)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale")
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--max-samples", type=int, default=2200)
    a = ap.parse_args()

    dev, platform, gems = setup(a.flagscale_root, "cuda", None, a.seed)
    B = build(a.conf, dev, a.max_samples)
    cfg, model, processor, named, optimizer = B["cfg"], B["model"], B["processor"], B["named"], B["optimizer"]
    trainable = [p for _, p in named]
    import flagscale.train.losses.retrieval as loss_mod
    import flagscale.train.train_retrieval as tr
    from flagscale.train.losses.retrieval import loss_for_batch
    from flagscale.train.train_retrieval import autocast_context, build_lr_scheduler

    task, temperature = str(cfg.task), float(cfg.temperature)
    accum = int(cfg.gradient_accumulation_steps)
    dtype_name = str(cfg.model.get("torch_dtype", "bf16"))
    max_norm = float(cfg.optimizer.get("max_grad_norm", 0) or 0)
    lr_scheduler, _warm, _sched = build_lr_scheduler(
        cfg.optimizer, optimizer, total_steps=cfg.optimizer.get("lr_decay_steps") or None)
    stream = iter(B["loaders"][0])
    loss_window = tr.LossWindow()
    current = {}

    orig_move = loss_mod.move_features
    orig_to = loss_mod._to_device

    def timed_move(*args, **kwargs):
        t = time.perf_counter()
        out = orig_move(*args, **kwargs)
        current["move_features_s"] = current.get("move_features_s", 0.0) + (time.perf_counter() - t)
        return out

    def timed_to(*args, **kwargs):
        t = time.perf_counter()
        out = orig_to(*args, **kwargs)
        current["h2d_s"] = current.get("h2d_s", 0.0) + (time.perf_counter() - t)
        current["h2d_calls"] = current.get("h2d_calls", 0) + 1
        return out

    loss_mod.move_features = timed_move
    loss_mod._to_device = timed_to
    orig_flush = loss_window.flush

    def timed_flush():
        t = time.perf_counter()
        out = orig_flush()
        current["flush_s"] = current.get("flush_s", 0.0) + (time.perf_counter() - t)
        return out

    loss_window.flush = timed_flush

    steps = []
    all_losses = []
    for step in range(a.steps):
        current = {}
        t_step = time.perf_counter()
        t_epoch = time.time()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(accum):
            t = time.perf_counter()
            batch = next(stream)
            current["fetch_s"] = current.get("fetch_s", 0.0) + (time.perf_counter() - t)
            t = time.perf_counter()
            with autocast_context(dev, dtype_name):
                raw = loss_for_batch(model, processor, task, batch, dev, temperature)
            current["loss_fn_cpu_s"] = current.get("loss_fn_cpu_s", 0.0) + (time.perf_counter() - t)
            if not loss_window.defer_sync and not torch.isfinite(raw):
                raise FloatingPointError("non-finite loss")
            t = time.perf_counter()
            (raw / accum).backward()
            current["backward_cpu_s"] = current.get("backward_cpu_s", 0.0) + (time.perf_counter() - t)
            t = time.perf_counter()
            values = loss_window.add(raw)
            tr.check_loss_values(values)
            losses.extend(values)
            if micro == accum - 1:
                flushed = loss_window.flush()
                tr.check_loss_values(flushed)
                losses.extend(flushed)
            current["window_add_s"] = current.get("window_add_s", 0.0) + (time.perf_counter() - t)
        t = time.perf_counter()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm)
        current["clip_s"] = current.get("clip_s", 0.0) + (time.perf_counter() - t)
        t = time.perf_counter()
        lr_used = float(optimizer.param_groups[0].get("lr", 0.0))
        optimizer.step()
        current["opt_step_s"] = current.get("opt_step_s", 0.0) + (time.perf_counter() - t)
        if lr_scheduler is not None:
            lr_scheduler.step()
        t = time.perf_counter()
        torch.cuda.synchronize()
        current["sync_s"] = current.get("sync_s", 0.0) + (time.perf_counter() - t)
        wall = time.perf_counter() - t_step
        t_end = time.time()
        all_losses.extend(losses)
        rec = {
            "step": step + 1,
            "start_epoch": round(t_epoch, 3),
            "end_epoch": round(t_end, 3),
            "wall_ms": round(wall * 1000, 1),
            "loss_mean_6dp": round(sum(losses) / max(len(losses), 1), 6),
            "lr": round(lr_used, 12),
            "losses": [round(x, 6) for x in losses],
        }
        for key in ("fetch_s", "loss_fn_cpu_s", "move_features_s", "h2d_s", "backward_cpu_s",
                    "window_add_s", "flush_s", "clip_s", "opt_step_s", "sync_s"):
            rec[key[:-2] + "_ms"] = round(current.get(key, 0.0) * 1000, 2)
        rec["h2d_calls"] = current.get("h2d_calls", 0)
        steps.append(rec)
        print(f"trace step {step+1}: wall={rec['wall_ms']}ms fetch={rec['fetch_ms']} "
              f"lossfn={rec['loss_fn_cpu_ms']} move={rec['move_features_ms']} h2d={rec['h2d_ms']} "
              f"backward={rec['backward_cpu_ms']} flush={rec['flush_ms']} opt={rec['opt_step_ms']} "
              f"sync={rec['sync_ms']}", flush=True)
    out = {
        "label": a.label, "steps": a.steps, "seed": a.seed, "max_samples": a.max_samples,
        "switches": {
            "pinned_h2d": bool(loss_mod._PINNED_H2D),
            "fast_attn_mask": bool(loss_mod._FAST_ATTN_MASK),
            "defer_loss_sync": bool(loss_window.defer_sync),
            "strict_stats": bool(loss_mod._STRICT_STATS),
        },
        "optimizer_impl": optimizer_impl(optimizer),
        "source_hashes": source_hashes(a.flagscale_root, None),
        "resource_usage": {
            "host_rss_peak_kb": int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss),
            "device_memory_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        },
        "strict_stats_final": {
            "pinned_h2d": loss_mod.pinned_h2d_stats(),
            "defer_loss": tr.defer_loss_stats(),
            "loss_window": {"adds": loss_window.adds, "flushes": loss_window.flushes, "values": loss_window.values},
        },
        "steps": steps,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()

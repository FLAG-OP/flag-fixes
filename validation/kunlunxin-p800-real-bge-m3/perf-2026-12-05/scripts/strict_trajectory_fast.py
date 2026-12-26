#!/usr/bin/env python3
"""Exact strict trajectory runner with shared train_epoch loss-window logic.

- Uses flagscale.train.train_retrieval.LossWindow and check_loss_values directly,
  so the accumulation-window handling is shared with the original trainer.
- Checks finiteness on the device of real gradients before clipping, real
  parameters and AdamW state after optimizer.step, and loss in the shared
  window.  First anomaly step/category/tensor is recorded.
- Records actual loaded module hashes, parsed switch values, input
  fingerprints, pinned-H2D/mask/defer counters (when FLAGSCALE_STRICT_STATS=1),
  host RSS and device memory peak.
- Saves the original trainer-shaped final state (params/grads/optimizer_state).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bge_numerics_common import (batch_fingerprint, build, env_snapshot, optimizer_impl,  # noqa: E402
                                 setup, sha256_file, source_hashes)


def digest(t: torch.Tensor | None) -> str:
    if t is None:
        return "none"
    h = hashlib.sha256()
    h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def param_digest(params) -> str:
    return hashlib.sha256(b"".join(bytes.fromhex(digest(p)) for p in params)).hexdigest()[:16]


def host_rss_peak_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _nonfinite_check(entries):
    """entries: iterable of (name, tensor-or-None). Returns (count, checked, first)."""
    used = []
    gpu_sum = None
    cpu_sum = 0
    for name, tensor in entries:
        if tensor is None:
            continue
        used.append((name, tensor))
        count = (~torch.isfinite(tensor)).sum()
        if count.device.type == "cpu":
            cpu_sum += int(count.item())
        else:
            gpu_sum = count if gpu_sum is None else gpu_sum + count
    gpu_total = int(gpu_sum.item()) if gpu_sum is not None else 0
    total = cpu_sum + gpu_total
    first = None
    if total:
        for name, tensor in used:
            count = int((~torch.isfinite(tensor)).sum().item())
            if count:
                first = {"tensor": name, "nonfinite": count}
                break
    return total, len(used), first


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale")
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--flaggems-root", default=None)
    ap.add_argument("--save-final", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    a = ap.parse_args()

    dev, platform, gems_enabled = setup(a.flagscale_root, "cuda", a.flaggems_include, a.seed)
    os.makedirs(os.path.join(a.out, a.label), exist_ok=True)
    started = time.time()
    B = build(a.conf, dev, a.max_samples)
    cfg, model, processor, named, optimizer = B["cfg"], B["model"], B["processor"], B["named"], B["optimizer"]
    trainable = [p for _, p in named]
    import flagscale.models.retrieval.transformer_encoder as te_mod
    import flagscale.train.losses.retrieval as loss_mod
    import flagscale.train.train_retrieval as tr
    from flagscale.train.losses.retrieval import loss_for_batch
    from flagscale.train.train_retrieval import autocast_context, build_lr_scheduler

    loaded_files = {}
    for mod in (tr, te_mod, loss_mod):
        path = os.path.realpath(mod.__file__)
        if path not in loaded_files:
            loaded_files[path] = sha256_file(path)
    tree_hashes = source_hashes(a.flagscale_root, a.flaggems_root)
    tree_flat = {}
    if isinstance(tree_hashes.get("flagscale"), dict):
        for rel, h in tree_hashes["flagscale"].items():
            tree_flat[os.path.realpath(os.path.join(a.flagscale_root, rel))] = h
    else:
        for rel, h in tree_hashes.items():
            if isinstance(h, str) and "/" in rel:
                tree_flat[os.path.realpath(os.path.join(a.flagscale_root, rel))] = h

    task, temperature = str(cfg.task), float(cfg.temperature)
    accum, dtype_name = int(cfg.gradient_accumulation_steps), str(cfg.model.get("torch_dtype", "bf16"))
    max_grad_norm = float(cfg.optimizer.get("max_grad_norm", 0) or 0)
    lr_scheduler, warmup_steps, _sched = build_lr_scheduler(
        cfg.optimizer, optimizer, total_steps=cfg.optimizer.get("lr_decay_steps") or None
    )
    stream = iter(B["loaders"][0])
    switches = {
        "FLAGSCALE_PINNED_H2D": {"env": os.environ.get("FLAGSCALE_PINNED_H2D"),
                                 "parsed": bool(loss_mod._PINNED_H2D)},
        "FLAGSCALE_FAST_ATTN_MASK": {"env": os.environ.get("FLAGSCALE_FAST_ATTN_MASK"),
                                     "parsed": bool(te_mod._FAST_ATTN_MASK),
                                     "parsed_losses": bool(loss_mod._FAST_ATTN_MASK)},
        "FLAGSCALE_DEFER_LOSS_SYNC": {"env": os.environ.get("FLAGSCALE_DEFER_LOSS_SYNC"),
                                      "parsed": bool(tr._DEFER_LOSS_SYNC)},
        "FLAGSCALE_STRICT_STATS": {"env": os.environ.get("FLAGSCALE_STRICT_STATS"),
                                   "parsed": bool(tr._STRICT_STATS)},
    }
    out = {
        "label": a.label, "conf": a.conf, "conf_sha256": sha256_file(a.conf),
        "steps": a.steps, "seed": a.seed, "batch_rows": int(cfg.batch_size), "accum": accum,
        "flaggems_include": a.flaggems_include, "gems_enabled": bool(gems_enabled),
        "flagscale_root": a.flagscale_root,
        "source_hashes": tree_hashes,
        "loaded_module_hashes": loaded_files,
        "loaded_matches_tree": all(tree_flat.get(p) == h for p, h in loaded_files.items() if p in tree_flat),
        "env_snapshot": env_snapshot(), "switches": switches,
        "optimizer_impl": optimizer_impl(optimizer),
        "warmup_steps": warmup_steps, "lr_schedule": str(cfg.optimizer.get("lr_decay_style")),
        "max_grad_norm": max_grad_norm, "dtype": dtype_name, "temperature": temperature,
        "runner": "strict_trajectory_fast.py (shared LossWindow/check_loss_values with train_epoch; device-aggregated nonfinite checks before clip and after step)",
        "consumed_micro_batches": [], "steps_record": [],
        "first_anomaly": None, "diagnostics_enabled": True,
    }
    _h = hashlib.sha256()
    for _, _p in named:
        _h.update(_p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    out["initial_param_sha16"] = _h.hexdigest()[:16]

    loss_window = tr.LossWindow()
    fp_all = hashlib.sha256()
    failures = 0
    expected_no_grad = set()
    for step in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        padded = {}
        step_losses: list[float] = []
        step_anomaly = None
        t0 = time.perf_counter()
        try:
            for micro in range(accum):
                batch = next(stream)
                fp = batch_fingerprint(model, batch)
                fp_all.update(json.dumps(fp, sort_keys=True).encode())
                out["consumed_micro_batches"].append({"step": step, **fp})
                for k, v in fp.items():
                    if isinstance(v, dict):
                        padded.setdefault(k, []).append(v["padded_length"])
                with autocast_context(dev, dtype_name):
                    raw_loss = loss_for_batch(model, processor, task, batch, dev, temperature)
                if not loss_window.defer_sync and not torch.isfinite(raw_loss):
                    raise FloatingPointError(f"Non-finite training loss: {raw_loss.detach().item()}")
                (raw_loss / accum).backward()
                values = loss_window.add(raw_loss)
                tr.check_loss_values(values)
                step_losses.extend(values)
                if micro == accum - 1:
                    flushed = loss_window.flush()
                    tr.check_loss_values(flushed)
                    step_losses.extend(flushed)
        except FloatingPointError as exc:
            failures += 1
            step_anomaly = {"step": step, "category": "loss", "detail": str(exc)}
            if out["first_anomaly"] is None:
                out["first_anomaly"] = step_anomaly
            rec = {
                "step": step, "wall_ms": None, "micro_losses": [round(x, 6) for x in step_losses],
                "step_loss_mean": round(sum(step_losses) / max(len(step_losses), 1), 6),
                "lr": float(optimizer.param_groups[0].get("lr", 0.0)),
                "padded_lengths": padded,
                "loss_nonfinite": 1, "grad_nonfinite": None, "params_nonfinite": None,
                "optimizer_state_nonfinite": None,
                "diagnostics": {"loss": True, "gradients": False, "params": False, "optimizer_state": False},
                "first_anomaly": step_anomaly,
            }
            out["steps_record"].append(rec)
            print(f"step {step}: LOSS ANOMALY {exc}", flush=True)
            break

        grad_total, grad_checked, grad_first = _nonfinite_check(
            [(name, p.grad) for name, p in named if p.grad is not None]
        )
        # Expected no-grad parameters (e.g. unused pooler) are excluded from the
        # gradient check set but recorded for participation checks.
        grad_names = {name for name, p in named if p.grad is not None}
        expected_no_grad = {name for name, _ in named if name not in grad_names}

        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        lr_used = float(optimizer.param_groups[0].get("lr", 0.0))
        optimizer.step()
        state_entries = []
        for name, p in named:
            state = optimizer.state.get(p, {})
            for key in ("exp_avg", "exp_avg_sq", "step"):
                tensor = state.get(key)
                if tensor is not None:
                    state_entries.append((f"{name}.{key}", tensor))
        param_total, param_checked, param_first = _nonfinite_check(named)
        state_total, state_checked, state_first = _nonfinite_check(state_entries)
        if lr_scheduler is not None:
            lr_scheduler.step()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0

        anomalies = []
        for category, total, first in (
            ("gradients", grad_total, grad_first),
            ("params", param_total, param_first),
            ("optimizer_state", state_total, state_first),
        ):
            if total:
                anomalies.append({"step": step, "category": category, "count": total,
                                  "tensor": (first or {}).get("tensor"),
                                  "tensor_nonfinite": (first or {}).get("nonfinite")})
        if anomalies:
            failures += len(anomalies)
            if out["first_anomaly"] is None:
                out["first_anomaly"] = anomalies[0]
            step_anomaly = anomalies[0]

        rec = {
            "step": step, "wall_ms": round(wall * 1000, 1),
            "micro_losses": [round(x, 6) for x in step_losses],
            "micro_losses_raw": list(step_losses),
            "step_loss_mean": round(sum(step_losses) / len(step_losses), 6),
            "step_loss_mean_raw": sum(step_losses) / len(step_losses),
            "lr": lr_used, "padded_lengths": padded,
            "loss_nonfinite": 0,
            "grad_nonfinite": grad_total, "params_nonfinite": param_total,
            "optimizer_state_nonfinite": state_total,
            "diagnostics": {"loss": True, "gradients": True, "params": True, "optimizer_state": True},
            "grad_tensors_checked": grad_checked,
            "params_tensors_checked": param_checked,
            "optimizer_state_tensors_checked": state_checked,
            "expected_no_grad_params": sorted(expected_no_grad),
            "first_anomaly": step_anomaly,
        }
        if step == a.steps - 1:
            rec["param_sha_16"] = param_digest(trainable)
        out["steps_record"].append(rec)
        if step == 0 or (step + 1) % 10 == 0 or step == a.steps - 1:
            print(f"step {step}: loss={rec['step_loss_mean']:.6f} lr={lr_used:.3e} wall={rec['wall_ms']:.1f}ms "
                  f"nf(g/p/o)={grad_total}/{param_total}/{state_total}", flush=True)

    out["expected_no_grad_params"] = sorted(expected_no_grad)
    out["input_fingerprint_all_consumed_sha16"] = fp_all.hexdigest()[:16]
    out["consumed_micro_batches_count"] = len(out["consumed_micro_batches"])
    out["elapsed_s"] = round(time.time() - started, 1)
    out["failures"] = failures
    out["loss_window"] = {"defer_sync": bool(loss_window.defer_sync), "adds": loss_window.adds,
                          "flushes": loss_window.flushes, "values": loss_window.values}
    out["strict_stats"] = {
        "pinned_h2d": loss_mod.pinned_h2d_stats(),
        "fast_attn_mask": te_mod.fast_attn_mask_stats(),
        "defer_loss": tr.defer_loss_stats(),
    }
    out["resource_usage"] = {
        "host_rss_peak_kb": host_rss_peak_kb(),
        "device_memory_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev.type == "cuda" else None,
    }
    json.dump(out, open(os.path.join(a.out, a.label, "summary.json"), "w"), indent=1)
    print(f"saved {a.out}/{a.label}/summary.json; fp {out['input_fingerprint_all_consumed_sha16']} "
          f"last_param_sha16 {out['steps_record'][-1].get('param_sha_16')} elapsed {out['elapsed_s']}s failures={failures}",
          flush=True)
    if a.save_final:
        state = {
            "params": [p.detach().to("cpu", copy=True) for p in trainable],
            "grads": [p.grad.detach().to("cpu", copy=True) if p.grad is not None else None for p in trainable],
            "names": [n for n, _ in named],
            "optimizer_state": {n: {k: (v.detach().to("cpu", copy=True) if torch.is_tensor(v) else v)
                                     for k, v in optimizer.state[p].items()}
                                for n, p in named if p in optimizer.state},
            "meta": {"label": a.label, "steps": a.steps, "seed": a.seed},
        }
        torch.save(state, a.save_final)
        print("saved final state:", a.save_final, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

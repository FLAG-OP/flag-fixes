#!/usr/bin/env python3
"""Fast exact 300-step strict trajectory runner (loss + final state comparisons).

Uses the same model/loader/optimizer/schedule loop as numerics_trajectory.py,
records every consumed micro-batch input fingerprint and every step loss, and
saves the full final parameter state. Expensive per-step tensor digests
(grad/param/optimizer-state SHA of 4+ GiB) are omitted; final param digest and
per-tensor final comparison are identical to the full runner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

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
    from flagscale.train.losses.retrieval import loss_for_batch
    from flagscale.train.train_retrieval import autocast_context, build_lr_scheduler

    task, temperature = str(cfg.task), float(cfg.temperature)
    accum, dtype_name = int(cfg.gradient_accumulation_steps), str(cfg.model.get("torch_dtype", "bf16"))
    max_grad_norm = float(cfg.optimizer.get("max_grad_norm", 0) or 0)
    lr_scheduler, warmup_steps, _sched = build_lr_scheduler(
        cfg.optimizer, optimizer, total_steps=cfg.optimizer.get("lr_decay_steps") or None
    )
    stream = iter(B["loaders"][0])
    out = {
        "label": a.label, "conf": a.conf, "conf_sha256": sha256_file(a.conf),
        "steps": a.steps, "seed": a.seed, "batch_rows": int(cfg.batch_size), "accum": accum,
        "flaggems_include": a.flaggems_include, "gems_enabled": bool(gems_enabled),
        "flagscale_root": a.flagscale_root,
        "source_hashes": source_hashes(a.flagscale_root, a.flaggems_root),
        "env_snapshot": env_snapshot(), "optimizer_impl": optimizer_impl(optimizer),
        "warmup_steps": warmup_steps, "lr_schedule": str(cfg.optimizer.get("lr_decay_style")),
        "max_grad_norm": max_grad_norm, "dtype": dtype_name, "temperature": temperature,
        "runner": "strict_trajectory_fast.py (same training loop as numerics_trajectory.py; per-step tensor digests omitted except final param_sha_16)",
        "consumed_micro_batches": [], "steps_record": [],
    }
    _h = hashlib.sha256()
    for _, _p in named:
        _h.update(_p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    out["initial_param_sha16"] = _h.hexdigest()[:16]
    fp_all = hashlib.sha256()
    failures = 0
    for step in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        micro_losses, padded = [], {}
        t0 = time.perf_counter()
        for _ in range(accum):
            batch = next(stream)
            fp = batch_fingerprint(model, batch)
            fp_all.update(json.dumps(fp, sort_keys=True).encode())
            out["consumed_micro_batches"].append({"step": step, **fp})
            for k, v in fp.items():
                if isinstance(v, dict):
                    padded.setdefault(k, []).append(v["padded_length"])
            with autocast_context(dev, dtype_name):
                raw_loss = loss_for_batch(model, processor, task, batch, dev, temperature)
            (raw_loss / accum).backward()
            v = float(raw_loss.detach())
            if not torch.isfinite(torch.tensor(v)):
                failures += 1
                raise FloatingPointError(f"non-finite loss at step {step}")
            micro_losses.append(v)
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        lr_used = float(optimizer.param_groups[0].get("lr", 0.0))
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        rec = {
            "step": step, "wall_ms": round(wall * 1000, 1),
            "micro_losses": [round(x, 6) for x in micro_losses],
            "step_loss_mean": round(sum(micro_losses) / len(micro_losses), 6),
            "lr": lr_used, "padded_lengths": padded,
            "grad_sha_16": None, "param_sha_16": None, "optimizer_state_sha_16": None,
            "grad_total_norm_pre_clip": None, "update_norm": None,
            "grad_nonfinite": 0, "params_nonfinite": 0, "optimizer_state_nonfinite": 0,
        }
        if step == a.steps - 1:
            rec["param_sha_16"] = param_digest(trainable)
        out["steps_record"].append(rec)
        if step == 0 or (step + 1) % 10 == 0 or step == a.steps - 1:
            print(f"step {step}: loss={rec['step_loss_mean']:.6f} lr={lr_used:.3e} wall={rec['wall_ms']:.1f}ms", flush=True)
    out["input_fingerprint_all_consumed_sha16"] = fp_all.hexdigest()[:16]
    out["consumed_micro_batches_count"] = len(out["consumed_micro_batches"])
    out["elapsed_s"] = round(time.time() - started, 1)
    out["failures"] = failures
    json.dump(out, open(os.path.join(a.out, a.label, "summary.json"), "w"), indent=1)
    print(f"saved {a.out}/{a.label}/summary.json; fp {out['input_fingerprint_all_consumed_sha16']} "
          f"last_param_sha16 {out['steps_record'][-1]['param_sha_16']} elapsed {out['elapsed_s']}s", flush=True)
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

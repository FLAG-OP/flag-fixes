#!/usr/bin/env python3
"""Free training trajectory with full input fingerprints (issue #9 sections 2.4 and 3.3).

Same building blocks as the trainer's train_epoch: loss / accumulation scaling, clipping,
optimizer.step, lr scheduler step. Every micro-batch is fingerprinted at the moment it is consumed
(token ids, attention mask, order, padded length per field) -- not by a pre-pass over the loader --
and the record carries the seed, dtype, accumulation, clip, optimizer implementation that actually ran,
and the source hashes. Per step: micro losses, parameter / gradient / optimizer-state digests, the
update norm ||p_t - p_{t-1}||, non-finite counts and memory. --save-final keeps params, post-clip
gradients and the optimizer state for cross-config quantified comparison.

    python3 numerics_trajectory.py --label native --flagscale-root /workspace/FlagScale-stock --out DIR --steps 6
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
from bge_numerics_common import (batch_fingerprint, build, env_snapshot, optimizer_impl, setup,  # noqa: E402
                                 sha256_file, source_hashes, forward_with_capture, tensor_stats)


def digest(t: torch.Tensor | None) -> str:
    if t is None:
        return "none"
    h = hashlib.sha256()
    h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def state_digests(optimizer) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            s = optimizer.state.get(p, {})
            for key in ("exp_avg", "exp_avg_sq", "step"):
                if key in s:
                    v = s[key]
                    h.update(digest(v).encode()); n += 1
    return h.hexdigest()[:16], n


def nonfinite_count(tensors) -> int:
    return sum(int((~torch.isfinite(t.detach().float())).sum()) for t in tensors if t is not None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--flaggems-root", default=None)
    ap.add_argument("--save-final", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--capture-step", type=int, default=-1)
    ap.add_argument("--capture-out", default=None)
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
    lr_scheduler, warmup_steps, _sched = build_lr_scheduler(cfg.optimizer, optimizer, total_steps=cfg.optimizer.get("lr_decay_steps") or None)
    stream = iter(B["loaders"][0])

    out = {"label": a.label, "conf": a.conf, "conf_sha256": sha256_file(a.conf), "steps": a.steps, "seed": a.seed,
           "batch_rows": int(cfg.batch_size), "accum": accum, "flaggems_include": a.flaggems_include,
           "gems_enabled": bool(gems_enabled), "flagscale_root": a.flagscale_root,
           "source_hashes": source_hashes(a.flagscale_root, a.flaggems_root), "env_snapshot": env_snapshot(),
           "optimizer_impl": optimizer_impl(optimizer), "warmup_steps": warmup_steps,
           "lr_schedule": str(cfg.optimizer.get("lr_decay_style")), "max_grad_norm": max_grad_norm, "dtype": dtype_name,
           "temperature": temperature, "consumed_micro_batches": [], "steps_record": []}
    h = hashlib.sha256()
    for _, p in named:
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    out["initial_param_sha16"] = h.hexdigest()[:16]
    fp_all = hashlib.sha256()
    failures = 0
    capture = None
    for step in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        micro_losses, padded = [], {}
        batches_for_step = []
        t0 = time.perf_counter()
        for _ in range(accum):
            batch = next(stream)
            batches_for_step.append(batch)
            fp = batch_fingerprint(model, batch)
            fp_all.update(json.dumps(fp, sort_keys=True).encode())
            out["consumed_micro_batches"].append({"step": step, **fp})
            for k, v in fp.items():
                if isinstance(v, dict):
                    padded.setdefault(k, []).append(v["padded_length"])
            with autocast_context(dev, dtype_name):
                raw_loss = loss_for_batch(model, processor, task, batch, dev, temperature)
            if not torch.isfinite(raw_loss):
                raise FloatingPointError(f"Non-finite training loss at step {step}: {raw_loss.detach().item()}")
            (raw_loss / accum).backward()
            micro_losses.append(float(raw_loss.detach()))
        grad_nonfinite = nonfinite_count(p.grad for p in trainable)
        pre_clip_norm = float(torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in trainable if p.grad is not None])).item()) if any(p.grad is not None for p in trainable) else 0.0
        grad_pre_rows = None
        grad_pre_global = None
        if step == a.capture_step:
            grad_pre_rows = []
            for n, p in named:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                grad_pre_rows.append({"name": n, "norm": round(float(g.norm()), 8),
                                      "max_abs": round(float(g.abs().max()), 8),
                                      "sha16": digest(g), "nonfinite": int((~torch.isfinite(g)).sum())})
            grad_pre_global = {"sum_norm": round(sum(r["norm"]**2 for r in grad_pre_rows)**0.5, 8),
                               "max_abs": max((r["max_abs"] for r in grad_pre_rows), default=0.0),
                               "tensors": len(grad_pre_rows)}
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        p_before = [p.detach().to("cpu", copy=True) for p in trainable]
        if step == a.capture_step:
            grad_rows = grad_pre_rows or []
            logits_rows = []
            with torch.no_grad():
                for batch in batches_for_step:
                    cap = forward_with_capture(model, batch, dev, temperature)
                    logits_rows.append({
                        "loss": round(float(cap["loss"]), 6),
                        "logits": {**tensor_stats(cap["logits"]), "sha16": digest(cap["logits"]),
                                   "shape": list(cap["logits"].shape)},
                        "anchors": {**tensor_stats(cap["anchors"]), "sha16": digest(cap["anchors"])},
                        "positives": {**tensor_stats(cap["positives"]), "sha16": digest(cap["positives"])},
                    })
            capture = {"label": a.label, "step": step, "seed": a.seed,
                       "optimizer_impl": optimizer_impl(optimizer), "input_fingerprint": fp_all.hexdigest()[:16],
                       "step_loss_mean": round(sum(micro_losses)/len(micro_losses), 6),
                       "micro_losses": [round(v, 6) for v in micro_losses],
                       "grad_rows": grad_rows,
                       "grad_global": grad_pre_global,
                       "logits": logits_rows}
        lr_used = optimizer.param_groups[0]["lr"]
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        update_sq, update_max_rel, changed = 0.0, 0.0, 0
        for pb, p in zip(p_before, trainable):
            pa = p.detach().float().cpu()
            d = pa - pb.float()
            update_sq += float((d * d).sum())
            changed += int((d != 0).sum())
        grad_sha = hashlib.sha256(b"".join(bytes.fromhex(digest(p.grad)) for p in trainable if p.grad is not None)).hexdigest()[:16]
        param_sha = hashlib.sha256(b"".join(bytes.fromhex(digest(p)) for p in trainable)).hexdigest()[:16]
        state_sha, state_items = state_digests(optimizer)
        state_nonfinite = sum(int((~torch.isfinite(s[k].detach().float())).sum())
                              for s in optimizer.state.values() for k in ("exp_avg", "exp_avg_sq") if k in s)
        if capture is not None and step == a.capture_step:
            param_rows = []
            for pb, (n, p) in zip(p_before, named):
                pa = p.detach().float().cpu()
                d = pa - pb.float()
                param_rows.append({"name": n, "pre_norm": round(float(pb.float().norm()), 8),
                                   "post_norm": round(float(pa.norm()), 8),
                                   "delta_norm": round(float(d.norm()), 8),
                                   "delta_max_abs": round(float(d.abs().max()), 8),
                                   "changed": int((d != 0).sum()), "numel": int(d.numel())})
            capture["param_rows"] = param_rows
            capture["param_global"] = {"pre_norm": round(sum(r["pre_norm"]**2 for r in param_rows)**0.5, 8),
                                       "post_norm": round(sum(r["post_norm"]**2 for r in param_rows)**0.5, 8),
                                       "delta_norm": round(sum(r["delta_norm"]**2 for r in param_rows)**0.5, 8),
                                       "changed": sum(r["changed"] for r in param_rows), "tensors": len(param_rows)}
        rec = {"step": step, "wall_ms": round(wall * 1000, 1), "micro_losses": [round(v, 6) for v in micro_losses],
               "step_loss_mean": round(sum(micro_losses) / len(micro_losses), 6), "lr": lr_used,
               "padded_lengths": padded, "grad_total_norm_pre_clip": pre_clip_norm, "grad_nonfinite": grad_nonfinite,
               "grad_sha_16": grad_sha, "param_sha_16": param_sha, "optimizer_state_sha_16": state_sha, "optimizer_state_items": state_items,
               "params_nonfinite": nonfinite_count(trainable), "optimizer_state_nonfinite": state_nonfinite,
               "update_norm": update_sq ** 0.5, "update_max_rel": update_max_rel, "params_changed_elements": changed,
               "max_memory_allocated_GB": round(torch.cuda.max_memory_allocated() / 1e9, 3)}
        failures += int(bool(grad_nonfinite or rec["params_nonfinite"] or state_nonfinite))
        out["steps_record"].append(rec)
        if capture is not None and step == a.capture_step:
            if a.capture_out:
                import json as _json
                _json.dump(capture, open(a.capture_out, "w"), indent=1)
                print(f"saved capture {a.capture_out}", flush=True)
            break
        print(f"step {step}: loss={rec['step_loss_mean']:.6f} lr={lr_used:.3e} |g|={pre_clip_norm:.4f} update={rec['update_norm']:.3e} "
              f"changed={changed} param={param_sha} grad={grad_sha} state={state_sha} wall={wall * 1000:.0f}ms", flush=True)
    out["input_fingerprint_all_consumed_sha16"] = fp_all.hexdigest()[:16]
    out["consumed_micro_batches_count"] = len(out["consumed_micro_batches"])
    out["elapsed_s"] = round(time.time() - started, 1)
    out["failures"] = failures
    json.dump(out, open(os.path.join(a.out, a.label, "summary.json"), "w"), indent=1)
    print(f"saved {a.out}/{a.label}/summary.json; input fingerprint {out['input_fingerprint_all_consumed_sha16']} over "
          f"{out['consumed_micro_batches_count']} consumed micro-batches; failures={failures}; exit {1 if failures else 0}", flush=True)
    if a.save_final:
        state = {"params": [p.detach().to("cpu", copy=True) for p in trainable],
                 "grads": [p.grad.detach().to("cpu", copy=True) if p.grad is not None else None for p in trainable],
                 "names": [n for n, _ in named],
                 "optimizer_state": {n: {k: (v.detach().to("cpu", copy=True) if torch.is_tensor(v) else v) for k, v in optimizer.state[p].items()} for n, p in named if p in optimizer.state},
                 "meta": {"label": a.label, "steps": a.steps, "seed": a.seed}}
        torch.save(state, a.save_final)
        print("saved final state:", a.save_final, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

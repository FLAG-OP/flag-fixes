#!/usr/bin/env python3
"""Fixed weights, fixed inputs: one forward + backward, no update (issue #9 section 3.1).

Isolates the forward / backward numerical difference of a configuration from optimizer rounding and
training-trajectory divergence. For each selected micro-batch the model is restored to the same
checkpoint, the RNG is reset to the same seed right before the forward (so dropout masks are the same
across configurations), the trainer's loss is computed through the trainer's own embedding_batch, and
the embeddings, logits, loss and every parameter gradient are saved -- before and after clipping.
Nothing is optimized, so a difference between two configurations is the kernels' and nothing else.

Batch selection covers short / median / full padded anchor length (scanned over the first --scan
micro-batches of the real loader) plus the first accumulation window, and any explicit indices.

    python3 numerics_fixed_step.py --label native --flagscale-root /workspace/FlagScale-stock --out DIR
    (config env per ablation_configs.sh: PYTHONPATH, XMLIR_*, GEMS_VENDOR, FLAGSCALE_ADAMW_FUSED)

Output: DIR/<label>/batch_<i>.pt (loss, logits, embeddings, grads pre/post clip, fingerprints) and
DIR/<label>/summary.json. Exit 0 on success, 1 on a non-finite value or a failed save.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bge_numerics_common import (batch_fingerprint, build, env_snapshot, forward_with_capture,  # noqa: E402
                                 grads_to_cpu, optimizer_impl, setup, sha256_file, source_hashes, tensor_stats,
                                 tokenized_fingerprint)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--flaggems-root", default=None, help="FlagGems tree on PYTHONPATH (for the hash record)")
    ap.add_argument("--select", default="first,short,median,full", help="first | short | median | full | explicit indices")
    ap.add_argument("--scan", type=int, default=48, help="micro-batches scanned for the length extremes")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-tensors", action="store_true", help="summary only (no .pt); comparisons then impossible")
    a = ap.parse_args()

    dev, platform, gems_enabled = setup(a.flagscale_root, "cuda", a.flaggems_include, a.seed)
    os.makedirs(os.path.join(a.out, a.label), exist_ok=True)
    started = time.time()
    B = build(a.conf, dev)
    cfg, model, named, optimizer = B["cfg"], B["model"], B["named"], B["optimizer"]
    temperature, dtype_name = float(cfg.temperature), str(cfg.model.get("torch_dtype", "bf16"))
    accum, max_grad_norm = int(cfg.gradient_accumulation_steps), float(cfg.optimizer.get("max_grad_norm", 0) or 0)
    from flagscale.train.train_retrieval import autocast_context

    # ---- select micro-batches by the longest padded field (positives / negatives are the long
    # passages; anchors are short queries) over the first --scan micro-batches of the real stream
    stream = iter(B["loaders"][0])
    scanned = []
    for i in range(a.scan):
        batch = next(stream)
        rec = tokenized_fingerprint(model, {k: list(v) for k, v in batch.items()})
        scanned.append((i, max(r["padded_length"] for r in rec.values()), batch))
    print("scanned padded lengths (longest field): " + " ".join(f"{i}:{L}" for i, L, _ in scanned), flush=True)
    chosen: dict[int, dict] = {}
    picks = set(p.strip() for p in a.select.split(",") if p.strip())
    for p in picks:
        if p == "first":
            for i in range(min(accum, len(scanned))):
                chosen[scanned[i][0]] = scanned[i][2]
        elif p in ("short", "full"):
            chosen[min(scanned, key=lambda t: t[1])[0] if p == "short" else max(scanned, key=lambda t: t[1])[0]] = None
        elif p == "median":
            ordered = sorted(scanned, key=lambda t: (t[1], t[0]))
            chosen[ordered[len(ordered) // 2][0]] = None
        elif p.isdigit():
            i = int(p)
            match = [t for t in scanned if t[0] == i]
            if match:
                chosen[i] = match[0][2]
    for i, _, batch in scanned:
        if i in chosen and chosen[i] is None:
            chosen[i] = batch
    del scanned
    print(f"selected micro-batches: {sorted(chosen)} (scanned {a.scan}, {time.time() - started:.0f} s)", flush=True)

    summary = {"label": a.label, "conf": a.conf, "conf_sha256": sha256_file(a.conf), "seed": a.seed,
               "batch_rows": int(cfg.batch_size), "accum": accum, "flaggems_include": a.flaggems_include,
               "gems_enabled": bool(gems_enabled), "flagscale_root": a.flagscale_root,
               "source_hashes": source_hashes(a.flagscale_root, a.flaggems_root),
               "env_snapshot": env_snapshot(), "optimizer_impl": optimizer_impl(optimizer),
               "temperature": temperature, "dtype": dtype_name, "max_grad_norm": max_grad_norm,
               "model_param_sha16": None, "scan": a.scan, "select": a.select, "batches": []}
    h = __import__("hashlib").sha256()
    for _, p in named:
        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    summary["model_param_sha16"] = h.hexdigest()[:16]   # identical checkpoint in every configuration

    failures = 0
    for idx in sorted(chosen):
        batch = chosen[idx]
        fp = batch_fingerprint(model, batch)
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(a.seed * 1000 + idx)        # same dropout masks in every configuration
        torch.cuda.synchronize(); t0 = time.time()
        with autocast_context(dev, dtype_name):
            cap = forward_with_capture(model, batch, dev, temperature)
        loss = cap["loss"]
        loss.backward()
        torch.cuda.synchronize(); wall = time.time() - t0
        grads_pre = grads_to_cpu(named)
        trainable = [p for _, p in named]
        total_norm_pre = float(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in grads_pre.values() if g is not None])).item()) if any(g is not None for g in grads_pre.values()) else 0.0
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        grads_post = grads_to_cpu(named)
        record = {"index": idx, "padded_length_anchor": fp["anchor"]["padded_length"],
                  "padded_length_longest": max(r["padded_length"] for r in fp.values() if isinstance(r, dict)), "fingerprint": fp,
                  "loss": float(loss.detach()), "logits_shape": list(cap["logits"].shape),
                  "negative_keys": cap["negative_keys"], "wall_ms": round(wall * 1000, 1), "dropout_seed": a.seed * 1000 + idx,
                  "grad_total_norm_pre_clip": total_norm_pre,
                  "grad_nonfinite_tensors": sum(1 for g in grads_pre.values() if g is not None and not torch.isfinite(g.float()).all()),
                  "grad_none_tensors": sum(1 for g in grads_pre.values() if g is None),
                  "grad_norm_pre_clip": {n: (tensor_stats(g)["norm"] if g is not None else None) for n, g in grads_pre.items()}}
        if not a.no_tensors:
            path = os.path.join(a.out, a.label, f"batch_{idx:03d}.pt")
            torch.save({"meta": {"label": a.label, "index": idx, "fingerprint": fp, "loss": record["loss"], "model_param_sha16": summary["model_param_sha16"]},
                        "logits": cap["logits"].detach().float().cpu(), "anchors": cap["anchors"].detach().float().cpu(),
                        "positives": cap["positives"].detach().float().cpu(),
                        "negatives": [n.detach().float().cpu() for n in cap["negatives"]],
                        "grads_pre": grads_pre, "grads_post": grads_post}, path)
            record["tensors"] = os.path.basename(path)
        bad = not (loss == loss) or not torch.isfinite(cap["logits"]).all() or record["grad_nonfinite_tensors"]
        failures += int(bad)
        summary["batches"].append(record)
        print(f"batch {idx}: padded {record['padded_length_anchor']}/{record['padded_length_longest']} loss {record['loss']:.6f} "
              f"|g|={total_norm_pre:.4f} nonfinite_grad_tensors={record['grad_nonfinite_tensors']} {wall * 1000:.0f} ms", flush=True)
    summary["elapsed_s"] = round(time.time() - started, 1)
    summary["failures"] = failures
    json.dump(summary, open(os.path.join(a.out, a.label, "summary.json"), "w"), indent=1)
    print(f"saved {a.out}/{a.label}/summary.json; failures={failures}; exit {1 if failures else 0}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

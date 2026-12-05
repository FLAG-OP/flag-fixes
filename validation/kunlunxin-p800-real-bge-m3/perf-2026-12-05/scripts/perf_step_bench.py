#!/usr/bin/env python3
"""Single-card full optimizer-step benchmark on the real BGE-M3 trainer path.

No profiler. Measures every complete step (all gradient-accumulation micro-batches + clip +
optimizer.step + synchronize), including data wait. The first step is cold; steps after
--warmup are steady state. Each process is one independent run.

    perf_step_bench.py --label native --out DIR --steps 8 --warmup 2 ...
"""
import argparse, json, os, statistics, sys, time
import torch

sys.path.insert(0, "/workspace/evidence")


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))]


def main():
    from bge_numerics_common import build, env_snapshot, flaggems_actual, optimizer_impl, setup, source_hashes
    from flagscale.train.losses.retrieval import loss_for_batch
    from flagscale.train.train_retrieval import autocast_context

    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8); ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--prewarm-steps", type=int, default=4)
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--flaggems-root", default=None)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--max-samples", type=int, default=600)
    a = ap.parse_args()
    dev, platform, gems = setup(a.flagscale_root, "cuda", a.flaggems_include, a.seed)
    B = build(a.conf, dev, a.max_samples)
    cfg, model, named, optimizer = B["cfg"], B["model"], B["named"], B["optimizer"]
    trainable = [p for _, p in named]
    accum = int(cfg.gradient_accumulation_steps)
    batch_size = int(cfg.batch_size)
    dtype_name = str(cfg.model.get("torch_dtype", "bf16"))
    max_norm = float(cfg.optimizer.get("max_grad_norm", 0) or 0)
    stream = iter(B["loaders"][0])
    prewarm_ms = []
    # compile/autotune each real shape once, then restart the deterministic loader for the
    # measured window.  The first prewarm step is the cold step.
    for step in range(a.prewarm_steps):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            batch = next(stream)
            with autocast_context(dev, dtype_name):
                loss = loss_for_batch(model, B["processor"], str(cfg.task), batch, dev, float(cfg.temperature))
            (loss / accum).backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm)
        optimizer.step()
        torch.cuda.synchronize()
        prewarm_ms.append((time.perf_counter() - t0) * 1000)
        print(f"prewarm {step}: {prewarm_ms[-1]:.1f} ms", flush=True)
    stream = iter(B["loaders"][0])
    walls, losses = [], []
    for step in range(a.steps):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            batch = next(stream)
            with autocast_context(dev, dtype_name):
                loss = loss_for_batch(model, B["processor"], str(cfg.task), batch, dev, float(cfg.temperature))
            (loss / accum).backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm)
        optimizer.step()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) * 1000
        walls.append(wall); losses.append(float(loss.detach()))
        print(f"step {step}: {wall:.1f} ms loss {losses[-1]:.6f}", flush=True)
    steady = walls[a.warmup:]
    samples_step = batch_size * accum
    result = {"label": a.label, "world": 1, "steps": a.steps, "warmup": a.warmup,
              "prewarm_steps": a.prewarm_steps, "prewarm_ms": [round(x, 1) for x in prewarm_ms],
              "batch_size": batch_size, "accum": accum, "samples_per_step": samples_step,
              "wall_ms_per_step": [round(x, 1) for x in walls],
              "cold_ms": round(prewarm_ms[0], 1),
              "steady_ms": [round(x, 1) for x in steady],
              "median_ms": round(statistics.median(steady), 1),
              "p50_ms": round(pct(steady, .50), 1), "p95_ms": round(pct(steady, .95), 1),
              "samples_per_s": round(samples_step / (statistics.median(steady) / 1000), 2),
              "losses": losses, "optimizer_impl": optimizer_impl(optimizer),
              "gems_enabled": bool(gems), "flaggems_include": a.flaggems_include,
              "env_snapshot": env_snapshot(),
              "source_hashes": source_hashes(a.flagscale_root, a.flaggems_root),
              "flaggems_actual": flaggems_actual()}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.label}.json")
    json.dump(result, open(path, "w"), indent=1)
    print(f"{a.label}: cold {prewarm_ms[0]:.1f} ms, steady median {result['median_ms']} ms, "
          f"{result['samples_per_s']} samples/s -> {path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Profile one full optimizer step (4 accumulation micro-batches) after prewarm.

Distinguishes device kernel time from host/launch overhead and groups Triton
kernel time by input shape, so a shape-specific GELU regression is visible.
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, "/workspace/evidence")


def rows_from(prof, group_by_shape=False):
    rows = []
    for e in prof.key_averages(group_by_input_shape=group_by_shape):
        dev = float(getattr(e, "self_device_time_total", 0) or 0)
        if dev <= 0:
            dev = float(getattr(e, "self_cuda_time_total", 0) or 0)
        cpu = float(getattr(e, "self_cpu_time_total", 0) or 0)
        if dev <= 0 and cpu <= 0:
            continue
        r = {"name": e.key, "calls": e.count, "device_us": round(dev, 1), "cpu_us": round(cpu, 1)}
        if group_by_shape:
            r["input_shapes"] = str(getattr(e, "input_shapes", ""))
        rows.append(r)
    rows.sort(key=lambda r: r["device_us"], reverse=True)
    return rows


def main():
    from bge_numerics_common import build, env_snapshot, flaggems_actual, optimizer_impl, setup
    from flagscale.train.losses.retrieval import loss_for_batch
    from flagscale.train.train_retrieval import autocast_context
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale")
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--prewarm", type=int, default=6)
    ap.add_argument("--max-samples", type=int, default=600)
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--full", action="store_true", help="save all kernel rows, not just the top 40")
    a = ap.parse_args()
    dev, _, gems = setup(a.flagscale_root, "cuda", a.flaggems_include, 42)
    B = build(a.conf, dev, a.max_samples)
    cfg, model, named, opt = B["cfg"], B["model"], B["named"], B["optimizer"]
    trainable = [p for _, p in named]
    accum = int(cfg.gradient_accumulation_steps)
    dtype = str(cfg.model.get("torch_dtype", "bf16"))
    max_norm = float(cfg.optimizer.get("max_grad_norm", 0) or 0)
    stream = iter(B["loaders"][0])
    prewarm_ms = []
    for _ in range(a.prewarm):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            batch = next(stream)
            with autocast_context(dev, dtype):
                loss = loss_for_batch(model, B["processor"], str(cfg.task), batch, dev, float(cfg.temperature))
            (loss / accum).backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm)
        opt.step(); torch.cuda.synchronize()
        prewarm_ms.append((time.perf_counter() - t0) * 1000)
        print(f"prewarm {len(prewarm_ms)-1}: {prewarm_ms[-1]:.1f} ms", flush=True)
    stream = iter(B["loaders"][0])
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True) as prof:
        t0 = time.perf_counter(); opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            batch = next(stream)
            with autocast_context(dev, dtype):
                loss = loss_for_batch(model, B["processor"], str(cfg.task), batch, dev, float(cfg.temperature))
            (loss / accum).backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm)
        opt.step(); torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) * 1000
    rows = rows_from(prof)
    shaped = rows_from(prof, group_by_shape=True)
    out = {"label": a.label, "wall_ms": round(wall, 1), "gems": bool(gems),
           "flaggems_include": a.flaggems_include, "prewarm_ms": [round(x, 1) for x in prewarm_ms],
           "optimizer_impl": optimizer_impl(opt), "env_snapshot": env_snapshot(),
           "flaggems_actual": flaggems_actual(),
           "device_us_total": round(sum(r["device_us"] for r in rows), 1),
           "cpu_us_total": round(sum(r["cpu_us"] for r in rows), 1),
           "kernel_calls": sum(r["calls"] for r in rows),
           "kernels_top": rows[:400] if a.full else rows[:40],
           "by_input_shape_top": shaped[:400] if a.full else shaped[:40]}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, a.label + ".json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"{a.label}: wall {wall:.1f} ms device {out['device_us_total']/1000:.1f} ms "
          f"cpu {out['cpu_us_total']/1000:.1f} ms calls {out['kernel_calls']} "
          f"fused={out['optimizer_impl']['fused']} gems={gems} -> {path}", flush=True)
if __name__ == "__main__":
    main()

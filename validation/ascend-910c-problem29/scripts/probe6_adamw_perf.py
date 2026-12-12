"""Ascend 910C probe 6: AdamW stock vs fused on 910C — device step time,
kernel-launch count (torch_npu profiler enqueue instances), peak memory, for
(a) single [1024,1024] param, (b) 336-tensor BGE-M3-like config (PR3
attribution口径). Correctness trajectories archived by adamw_check.py; this
probe adds performance/launch evidence.

NPU adaptation: launch counts come from torch_npu.profiler msprof traces
(torch.profiler CUDA activity captures no NPU device events on this stack).
"""
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import npuprof  # noqa: E402

OUT = {"torch": torch.__version__, "device": torch.npu.get_device_name(0)}


def build_params(kind):
    g = torch.Generator(device="cpu").manual_seed(9)
    if kind == "single":
        shapes = [(1024, 1024)]
    else:  # bge336: 336 tensors — 112 x [4096,1280] w, 112 x [1280] b, 112 x [1280,512]
        shapes = [(4096, 1280)] * 112 + [(1280,)] * 112 + [(1280, 512)] * 112
    return [torch.nn.Parameter((torch.randn(s, generator=g, dtype=torch.float32) * 0.02).to("npu")) for s in shapes]


def run(kind, opt_kind, steps=5):
    params = build_params(kind)
    kw = dict(lr=1e-3, weight_decay=0.01)
    if opt_kind == "fused":
        kw["fused"] = True
    opt = torch.optim.AdamW(params, **kw)
    grads = [torch.randn_like(p) for p in params]
    times = []
    torch.npu.reset_peak_memory_stats()
    for _ in range(steps):
        for p, gr in zip(params, grads):
            p.grad = gr
        s = torch.npu.Event(True)
        e = torch.npu.Event(True)
        s.record()
        opt.step()
        e.record()
        torch.npu.synchronize()
        times.append(s.elapsed_time(e))
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated()
    # launch count: profile one step via torch_npu msprof
    for p, gr in zip(params, grads):
        p.grad = gr
    torch.npu.synchronize()
    ks = npuprof.profile_kernels(lambda: opt.step(), iters=1, warmup=0)
    launches = ks["enqueue_instances"]
    return {"step_ms_median": round(statistics.median(times[1:]), 3), "step_ms_first": round(times[0], 3),
            "peak_mem_bytes": peak, "enqueue_instances_per_step": launches,
            "enqueue_name_sample": ks["enqueue_names"][:6]}


for kind in ("single", "bge336"):
    OUT[kind] = {}
    for opt_kind in ("stock", "fused"):
        try:
            OUT[kind][opt_kind] = run(kind, opt_kind)
        except Exception as e:
            OUT[kind][opt_kind] = {"error": f"{type(e).__name__}: {e}"}

with open("results/probe6_adamw_perf.json", "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps(OUT, indent=1))

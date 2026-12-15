"""Ascend 910C probe 5 v2: overhead attribution (review-directed, same
methodology as ZW810E issue #5 round-2).

native and FlagGems measured in SEPARATE processes (enable() at import makes
same-process "native" labels invalid). Main process does the linear fit
(intercept/slope) from the per-process size sweep 0.3M..98M, plus
direct-entry vs aten-entry kernel-set + timing verification inside the gems
process.

Host enqueue = min over batches of (wall to enqueue N calls without sync)/N
— HOST-side per-call cost only. Event timing = median npu-Event after warmup
(JIT excluded).
"""
import json
import os
import subprocess
import sys

import numpy as np

CHILD = r'''
import json, statistics, sys, time
import torch
import torch.nn.functional as F
mode = sys.argv[1]
if mode == "gems":
    import flag_gems
    flag_gems.enable()

def event_p50(fn, iters=30, warmup=5):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ev=[(torch.npu.Event(True),torch.npu.Event(True)) for _ in range(iters)]
    for s,e in ev:
        s.record(); fn(); e.record()
    torch.npu.synchronize()
    return statistics.median(s.elapsed_time(e) for s,e in ev)

def enqueue_us(fn, iters=50, warmup=5):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    best = None
    for _ in range(5):
        t0=time.perf_counter()
        for _ in range(iters): fn()
        dt=(time.perf_counter()-t0)/iters*1e3
        torch.npu.synchronize()
        best = dt if best is None else min(best, dt)
    return round(best,4)

g=torch.Generator(device="cpu").manual_seed(5)
out={}
for n in (1228800, 12288000):
    x=torch.randn(n,generator=g,dtype=torch.float32).to("npu")
    out[str(n)]={"gelu_event_ms":round(event_p50(lambda:F.gelu(x)),4),
                 "gelu_enqueue_ms":enqueue_us(lambda:F.gelu(x)),
                 "add_event_ms":round(event_p50(lambda:x+x),4),
                 "add_enqueue_ms":enqueue_us(lambda:x+x)}
print(json.dumps({"mode":mode,"measure":out}))
'''

SWEEP = r'''
import json, statistics, sys
import torch
import torch.nn.functional as F
mode = sys.argv[1]
if mode == "gems":
    import flag_gems
    flag_gems.enable()
def event_p50(fn, iters=30, warmup=5):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ev=[(torch.npu.Event(True),torch.npu.Event(True)) for _ in range(iters)]
    for s,e in ev:
        s.record(); fn(); e.record()
    torch.npu.synchronize()
    return round(statistics.median(s.elapsed_time(e) for s,e in ev),4)
g=torch.Generator(device="cpu").manual_seed(5)
res={}
for n in (307200, 1228800, 4915200, 12288000, 49152000, 98304000):
    x=torch.randn(n,generator=g,dtype=torch.float32).to("npu")
    res[str(n)]={"gelu":event_p50(lambda:F.gelu(x)),"add":event_p50(lambda:x+x)}
print(json.dumps(res))
'''

CODE3 = r'''
import json, statistics, time
import torch
import torch.nn.functional as F
import flag_gems
import npuprof
flag_gems.enable()
def event_p50(fn, iters=30, warmup=5):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ev=[(torch.npu.Event(True),torch.npu.Event(True)) for _ in range(iters)]
    for s,e in ev:
        s.record(); fn(); e.record()
    torch.npu.synchronize()
    return round(statistics.median(s.elapsed_time(e) for s,e in ev),4)
def enqueue_ms(fn, iters=50, warmup=5):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    best=None
    for _ in range(5):
        t0=time.perf_counter()
        for _ in range(iters): fn()
        dt=(time.perf_counter()-t0)/iters*1e3
        torch.npu.synchronize()
        best=dt if best is None else min(best,dt)
    return round(best,4)
out={}
for n in (1228800, 12288000):
    x=torch.randn(n,generator=torch.Generator(device="cpu").manual_seed(5),dtype=torch.float32).to("npu")
    ka = npuprof.profile_kernels(lambda: F.gelu(x), iters=2, warmup=1)
    kd = npuprof.profile_kernels(lambda: flag_gems.gelu(x), iters=2, warmup=1)
    aten_names = ka["enqueue_names"] + ka["device_kernel_names"]
    direct_names = kd["enqueue_names"] + kd["device_kernel_names"]
    out[str(n)]={"aten_kernels":[k[:60] for k in aten_names],"direct_kernels":[k[:60] for k in direct_names],
        "same_kernel_set":bool(set(ka["enqueue_names"])==set(kd["enqueue_names"])),
        "aten_event_ms":event_p50(lambda:F.gelu(x)),"direct_event_ms":event_p50(lambda:flag_gems.gelu(x)),
        "aten_enqueue_ms":enqueue_ms(lambda:F.gelu(x)),"direct_enqueue_ms":enqueue_ms(lambda:flag_gems.gelu(x))}
print(json.dumps(out))
'''


DEVICE = r'''
import json, os, sys, tempfile
import torch
import torch_npu
import torch_npu.profiler as msprof
import torch.nn.functional as F
mode = sys.argv[1]
if mode == "gems":
    import flag_gems
    flag_gems.enable()

ITERS = 5

def device_exec(fn):
    """device-execution events from one msprof trace: per-call total + per-kernel avg.
    Excludes host-side/memory-manager rows (Computing/Free/torch_to_npu)."""
    for _ in range(2): fn()
    torch.npu.synchronize()
    cwd0 = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        try:
            with msprof.profile(activities=[msprof.ProfilerActivity.CPU, msprof.ProfilerActivity.NPU]) as prof:
                for _ in range(ITERS):
                    prof.step(); fn()
                torch.npu.synchronize()
            prof.export_chrome_trace(os.path.join(td, "t.json"))
        finally:
            os.chdir(cwd0)
        t = json.load(open(os.path.join(td, "t.json")))
    evs = t["traceEvents"] if isinstance(t, dict) else t
    agg = {}
    for e in evs:
        n = e.get("name") or ""
        if e.get("cat") is not None or e.get("dur") is None:
            continue
        if n in ("Computing", "Free", "torch_to_npu") or n.startswith("Model"):
            continue
        agg.setdefault(n, []).append(e["dur"])
    per_kernel = {n: {"instances": len(ds), "avg_us": round(sum(ds)/len(ds), 3)} for n, ds in agg.items()}
    total_us_per_call = round(sum(sum(ds) for ds in agg.values()) / ITERS, 3)
    return {"per_kernel": per_kernel, "total_device_us_per_call": total_us_per_call}

g = torch.Generator(device="cpu").manual_seed(5)
res = {}
for n in (1228800, 12288000):
    x = (torch.randn(n, generator=g)).to("npu")
    res[str(n)] = {"gelu_fp32": device_exec(lambda: F.gelu(x)),
                   "add_fp32": device_exec(lambda: x + x)}
print(json.dumps({"mode": mode, "device_exec": res}))
'''

py = sys.executable
here = os.path.dirname(os.path.abspath(__file__))


def run_child(code, mode):
    env = dict(os.environ)
    env["PYTHONPATH"] = here + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    p = subprocess.run([py, "-c", code, mode], env=env, capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"probe5 child {mode} failed rc={p.returncode}")
    return json.loads(p.stdout.strip().splitlines()[-1])


procs = {m: run_child(CHILD, m) for m in ("native", "gems")}
OUT = {"child_measure": {m: procs[m]["measure"] for m in procs}}

sweep = {m: run_child(SWEEP, m) for m in ("native", "gems")}
SIZES = [307200, 1228800, 4915200, 12288000, 49152000, 98304000]
fit_block = {}
for op in ("gelu", "add"):
    ys_n = [sweep["native"][str(n)][op] for n in SIZES]
    ys_g = [sweep["gems"][str(n)][op] for n in SIZES]
    A = np.vstack([np.ones(len(SIZES)), np.array(SIZES, dtype=float)]).T

    def fit(ys):
        coef, *_ = np.linalg.lstsq(A, np.array(ys, dtype=float), rcond=None)
        return {"intercept_us": round(coef[0] * 1e3, 2), "slope_ns_per_elem": round(coef[1] * 1e6, 4)}

    fit_block[op] = {
        "rows": [{"elements": n, "native_ms": a, "gems_ms": b} for n, a, b in zip(SIZES, ys_n, ys_g)],
        "fit_native": fit(ys_n),
        "fit_gems": fit(ys_g),
        "fit_range": "0.3M..98M, 6 points, per-process isolation",
    }
OUT["size_sweep"] = fit_block

OUT["direct_vs_aten"] = run_child(CODE3, "gems")

# ---- device-execution durations at the same shapes (review round 1, item 3:
# keep or retract the "device kernel itself slower" claim with direct evidence;
# profiler inflates absolute device_time on this stack, so use it RELATIVELY
# native-vs-gems under the same profiler and the same shapes) ----
dev = {m: run_child(DEVICE, m)["device_exec"] for m in ("native", "gems")}
OUT["device_exec"] = dev

OUT["method_notes"] = {
    "event": "median of 30 npu-Event timed iterations after 5 warmup (JIT excluded); on idle device the event window includes host enqueue latency",
    "enqueue": "min over 5 batches of (host wall to enqueue 50 calls without sync)/50; measures HOST-side per-call cost only",
    "profiler": "kernel-name evidence only (torch_npu msprof chrome traces); profiler numbers NOT used for timing claims",
    "native_vs_gems": "strict per-process isolation: native process never imports flag_gems",
    "device_exec": "same-shape device-execution rows from msprof chrome traces (Computing/Free/torch_to_npu excluded); profiler inflates absolute device time, so only the native-vs-gems RATIO at the same shape is used in conclusions",
}
with open("results/probe5_overhead_attribution.json", "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps(OUT, indent=1))

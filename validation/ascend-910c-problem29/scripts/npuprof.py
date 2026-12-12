"""NPU (torch_npu) profiler helper for ascend-910c-problem29.

torch.profiler with ProfilerActivity.CUDA does NOT capture NPU device events
on this stack (torch_npu 2.10.0): verified pre-flight — key_averages() returns
CPU ops only. Hit/launch evidence must go through torch_npu.profiler (CANN
msprof) chrome traces, where:
  - native aten kernels appear as "Enqueue@aclnn<Op>" events (cat=enqueue);
  - FlagGems triton kernels appear as "Enqueue@<triton_kernel_name>" plus
    device-execution events with the kernel name (cat=None, with dur).
This module extracts kernel names + device durations from one profile run.
"""
import json
import os
import tempfile


def profile_kernels(fn, iters=3, warmup=2):
    """Run fn under torch_npu.profiler; return {"kernels": [...], "device_durs_us": {...}, "enqueue_names": [...]}.

    Device-execution events carry the triton kernel name with a duration; the
    native path shows enqueue names (Enqueue@aclnn*) and generic device rows.
    """
    import torch
    import torch_npu  # noqa: F401
    import torch_npu.profiler as msprof

    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    cwd0 = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="npu_prof_") as td:
        # torch_npu profiler writes its parse dir under cwd — keep it out of the repo
        os.chdir(td)
        try:
            trace_path = os.path.join(td, "trace.json")
            with msprof.profile(activities=[msprof.ProfilerActivity.CPU, msprof.ProfilerActivity.NPU]) as prof:
                for _ in range(iters):
                    prof.step()
                    fn()
                torch.npu.synchronize()
            prof.export_chrome_trace(trace_path)
        finally:
            os.chdir(cwd0)
        with open(trace_path) as f:
            t = json.load(f)
    events = t["traceEvents"] if isinstance(t, dict) else t

    device_durs = {}
    enqueue_names = []
    for e in events:
        name = e.get("name", "")
        cat = e.get("cat")
        if cat == "enqueue":
            enqueue_names.append(name)
        elif cat is None and name and not name.startswith("torch_to_npu") and e.get("dur") is not None:
            device_durs[name] = device_durs.get(name, 0.0) + e["dur"]
    # dedupe enqueue names, keep order
    seen, enq = set(), []
    for n in enqueue_names:
        if n not in seen:
            seen.add(n)
            enq.append(n)
    return {
        "device_kernel_names": sorted(device_durs),
        "device_dur_us_sum": {k: round(v, 2) for k, v in sorted(device_durs.items())},
        "enqueue_names": enq,
        "enqueue_instances": len(enqueue_names),
    }


def gelu_kernel_summary(fn, match=("gelu",)):
    ks = profile_kernels(fn, iters=1, warmup=1)
    hits = [k for k in ks["device_kernel_names"] + ks["enqueue_names"] if any(m in k.lower() for m in match)]
    return {"hit_names": hits[:8], "all": ks}

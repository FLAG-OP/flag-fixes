"""Ascend 910C problem29 performance matrix.

One process measures ONE config (native | gems_full | gems_selective) on ONE
flag_gems tree (baseline | candidate via PYTHONPATH) so process-level
isolation is preserved; the outer driver runs each (config, tree) 3x.

Fixed shapes (BGE-M3 workload scale, PR3 attribution口径, same as ZW810E
batch-2 for cross-platform comparability), warmup excludes JIT/first
compile, then N npu-Event timed iterations -> per-iter ms -> p50/p95 in JSON.
Memory: torch.npu.max_memory_allocated reset around the steady loop.
First-call (cold, incl. JIT) is recorded separately as cold_ms.
"""
import argparse
import json
import statistics
import sys

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, choices=["native", "gems_full", "gems_selective"])
ap.add_argument("--tree-label", default="baseline")
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--out", required=True)
args = ap.parse_args()

if args.config != "native":
    import flag_gems

    if args.config == "gems_selective":
        flag_gems.only_enable(include=["gelu", "gelu_backward", "gelu_and_mul"])
    else:
        flag_gems.enable()

SH = [12288000]  # 12.25M
MM = (4096, 1280)


def timed(fn, iters, warmup):
    t0 = __import__("time").perf_counter()
    fn()
    torch.npu.synchronize()
    cold_ms = (__import__("time").perf_counter() - t0) * 1e3
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    ev = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.npu.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in ev)
    p50 = statistics.median(ms)
    p95 = ms[int(round(0.95 * (len(ms) - 1)))]
    # percentiles are PER-PROCESS statistics of the 30 iterations;
    # cross-process aggregation (median of 3 process p50s) happens in reporting.
    return {"p50_ms": round(p50, 4), "p95_ms": round(p95, 4), "min_ms": round(ms[0], 4), "max_ms": round(ms[-1], 4),
            "cold_first_call_ms": round(cold_ms, 3),
            "peak_mem_bytes": torch.npu.max_memory_allocated(),
            "samples_ms": [round(v, 4) for v in ms]}


def bench_set():
    g = torch.Generator(device="cpu").manual_seed(7)

    def npu_randn(shape, dt, scale=1.0):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dt).to("npu")

    # (fn, expected output dtype name or None) — expected dtype is ASSERTED on the
    # pre-timing probe call and recorded in the JSON (review round 1, item 3:
    # the old cast_to/float32 lambda late-bound `dt` and actually ran
    # fp32->bf16->bf16; the target dtype is now bound as a default argument and
    # the output dtype is verified, not assumed)
    ops = {}
    errors = []
    for dt_name in ("float32", "bfloat16"):
        dt = getattr(torch, dt_name)
        x = npu_randn(SH, dt, 2.0)
        ops[f"gelu_fwd_none/{dt_name}"] = (lambda x=x: F.gelu(x), dt_name)
        ops[f"gelu_fwd_tanh/{dt_name}"] = (lambda x=x: F.gelu(x, approximate="tanh"), dt_name)
        xg = x.clone().requires_grad_(True)
        y = F.gelu(xg)
        gy = torch.autograd.grad(y.sum(), xg, retain_graph=False, create_graph=False)

        def gelu_fwd_bwd(xg=xg, gy=gy):
            xg.grad = None
            y2 = F.gelu(xg)
            y2.backward(gy[0])
            return None

        # NOTE: forward+backward timed together (label per review round 2)
        ops[f"gelu_fwd_bwd_none/{dt_name}"] = (gelu_fwd_bwd, None)
        # round trip via the OTHER dtype (fp32<->bf16; same-dtype second cast
        # would be a no-op). dt bound as default arg — no late binding.
        mid = torch.float32 if dt_name == "bfloat16" else torch.bfloat16
        ops[f"cast_to/{dt_name}"] = (lambda x=x, mid=mid, target=dt: x.to(mid).to(target), dt_name)
        ops[f"pointwise_add/{dt_name}"] = (lambda x=x: x + x, dt_name)
        ops[f"mul_scalar/{dt_name}"] = (lambda x=x: x * 0.5, dt_name)

    a = npu_randn(MM, torch.bfloat16)
    b = npu_randn(MM, torch.bfloat16)
    ops["gelu_and_mul/bf16"] = (lambda: F.gelu(a) * b, "bfloat16")  # two-kernel path as modeling code writes it
    if args.config == "native":
        ops["gelu_and_mul_fused/bf16"] = (lambda: F.gelu(a) * b, "bfloat16")
    else:
        import flag_gems as _fg
        ops["gelu_and_mul_fused/bf16"] = (lambda: _fg.gelu_and_mul(a, b), "bfloat16")
    x4 = npu_randn(MM, torch.float32)
    ops["findmax/fp32"] = (lambda: torch.max(x4, dim=-1), "float32")
    w = npu_randn((2048, 1280), torch.float32)
    ops["mm_transposed/fp32"] = (lambda: x4 @ w.t(), "float32")
    ops["transpose_copy/fp32"] = (lambda: w.t().contiguous(), "float32")
    q = npu_randn((8, 16, 512, 64), torch.bfloat16)
    ops["sdpa_fwd/bf16"] = (lambda: F.scaled_dot_product_attention(q, q, q), "bfloat16")

    def probe_output(fn):
        out = fn()
        t = out[0] if isinstance(out, (tuple, list)) else out
        if not torch.is_tensor(t):
            return {"kind": "no-tensor-output"}
        return {"dtype": str(t.dtype).replace("torch.", ""), "shape": list(t.shape), "device": t.device.type}

    res = {}
    for name, (fn, expected_dtype) in ops.items():
        try:
            probe = probe_output(fn)
            if expected_dtype is not None and probe.get("dtype") != expected_dtype:
                raise AssertionError(f"output dtype {probe.get('dtype')} != expected {expected_dtype}")
            r = timed(fn, args.iters, args.warmup)
            r["output_check"] = probe
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {e}"}
            errors.append(name)
        res[name] = r
    res["_meta"] = {"op_errors": errors, "all_ok": not errors}
    return res


out = {
    "config": args.config, "tree_label": args.tree_label,
    "device": torch.npu.get_device_name(0), "torch": torch.__version__,
    "torch_npu": __import__("torch_npu").__version__,
    "triton": __import__("triton").__version__,
    "iters": args.iters, "warmup": args.warmup,
    "results": bench_set(),
}
with open(args.out, "w") as f:
    json.dump(out, f, indent=1)
ok = out["results"]["_meta"]["all_ok"]
print("op_errors:", out["results"]["_meta"]["op_errors"], flush=True)
sys.exit(0 if ok else 1)

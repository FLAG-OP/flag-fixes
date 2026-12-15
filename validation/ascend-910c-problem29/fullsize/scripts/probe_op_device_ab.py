"""Op-level device-time + bitwise A/B for low-frequency FlagGems candidates at
training-representative shapes (issue #4 exploration, round-28 revision).

Round-27 lesson: include names must match the FlagGems IMPL FUNCTION name
(FULL_CONFIG_BY_FUNC is keyed by function name). div/where/linalg_vector_norm/
sum silently failed to register (impl names are true_divide/where_self/
vector_norm/sum_dim) and both A/B sides recorded the same ACLNN kernels.
This revision records per op: include name, registration status, the actual
overload dispatched, device call counts, key kernels, and a hit/fallback
classification — ops without hit evidence are marked 待确认 (pending), and
native-vs-native comparisons are never counted as a valid gems对照.

Run: ASCEND_RT_VISIBLE_DEVICES=2 PYTHONPATH=/root/FlagGems/src \
     python3 scripts/probe_op_device_ab.py --out results/op_device_ab_v2.json
"""
import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
import npuprof  # noqa: E402

DEV = "npu"
ITERS = 30
_MM_ROWS = ("free", "malloc", "allocation", "release", "notify", "event_wait",
            "computing", "communication", "memset", "memcpy", "sqe")


def sha16(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def _mk_ops():
    torch.manual_seed(7)
    # each entry: (include_name, fn, overload_prefix, input_desc)
    a32 = torch.randn(10, 1024, device=DEV, dtype=torch.float32)
    b32 = torch.randn(10, 1024, device=DEV, dtype=torch.float32)
    n32 = torch.randn(10, 1, device=DEV, dtype=torch.float32)
    logits = torch.randn(10, 40, device=DEV, dtype=torch.float32)
    target = torch.randint(0, 40, (10,), device=DEV, dtype=torch.int64)
    big = torch.randn(10, 454, 1024, device=DEV, dtype=torch.bfloat16)
    mask4d = torch.randn(10, 1, 454, 454, device=DEV, dtype=torch.bfloat16)
    cond = mask4d > 0
    return {
        # key: (include_name, fn, aten_prefix_for_overload_filter)
        "div.Tensor": ("true_divide", lambda: a32 / n32, "aten.div.",
                       "a[10,1024]fp32 / n[10,1]fp32 (broadcast, normalize path)"),
        "where.self": ("where_self", lambda: torch.where(cond, mask4d, torch.zeros_like(mask4d)), "aten.where.",
                       "cond[10,1,454,454]bool + x/y[10,1,454,454]bf16"),
        "linalg_vector_norm": ("vector_norm", lambda: torch.linalg.vector_norm(a32, dim=-1, keepdim=True), "aten.linalg_vector_norm",
                               "a[10,1024]fp32 dim=-1 keepdim (normalize path)"),
        "sum.dim_IntList": ("sum_dim", lambda: torch.sum(mask4d, dim=3), "aten.sum.",
                            "x[10,1,454,454]bf16 dim=3 (LAST dim — inner kernel)"),
        "sum.dim_IntList_noninner": ("sum_dim", lambda: torch.sum(big, dim=1), "aten.sum.",
                                     "x[10,454,1024]bf16 dim=1 (NON-inner sample, training-shape-like)"),
        "clamp_min": ("clamp_min", lambda: b32.clamp_min(1e-6), "aten.clamp.",
                      "b[10,1024]fp32"),
        "nll_loss_forward": ("nll_loss_forward",
                             lambda: torch.ops.aten.nll_loss_forward(logits, target, None, 0, -100)[0],
                             "aten.nll_loss_forward", "logits[10,40]fp32 + target[10]int64"),
        "log_softmax": ("log_softmax", lambda: torch._log_softmax(logits, -1, False), "aten._log_softmax",
                        "logits[10,40]fp32 dim=-1 (CE path)"),
        "tanh": ("tanh", lambda: torch.tanh(big), "aten.tanh", "big[10,454,1024]bf16"),
        "neg": ("neg", lambda: b32.neg(), "aten.neg", "b[10,1024]fp32"),
        "mul.Tensor": ("mul", lambda: a32 * b32, "aten.mul.",
                       "a[10,1024]fp32 x b[10,1024]fp32 (control: known real hit)")
    }


class _OverloadCensus(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        self.counts = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[str(func)] = self.counts.get(str(func), 0) + 1
        return func(*args, **(kwargs or {}))


def _hot_loop(fn, iters=ITERS):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
    torch.npu.synchronize()
    return r, (time.perf_counter() - t0) * 1000 / iters


def _device_us(fn, iters=ITERS):
    ks = npuprof.profile_kernels(fn, iters=iters, warmup=3)
    filtered = {k: round(v / iters, 1) for k, v in ks["device_dur_us_sum"].items()
                if not any(m in k.lower() for m in _MM_ROWS)}
    return sum(filtered.values()), filtered, ks["enqueue_instances"] / iters


def _classify(gems_kernels, native_kernels):
    """Hit = a device kernel absent from the native run that is not an aclnn*
    row (triton kernels appear as bare kernel names; aclnn rows start with
    aclnn). Same-kernel-set => no hit evidence."""
    gems_only = [k for k in gems_kernels if k not in native_kernels]
    triton_hits = [k for k in gems_only if not k.startswith("aclnn") and "kernel" in k.lower()]
    if triton_hits:
        return "triton-hit", sorted(triton_hits)
    if gems_only:
        return "delegated/other-new-kernel", sorted(gems_only)
    return "no-hit (identical kernel set)", []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/op_device_ab_v2.json")
    args = ap.parse_args()

    import flag_gems
    ops = _mk_ops()
    report = {"iters": ITERS, "include_matching": "impl function name (FULL_CONFIG_BY_FUNC)", "ops": {}}
    for key, (include, fn, overload_prefix, input_desc) in ops.items():
        # ---- native baseline (no registration) ----
        r_n, wall_n = _hot_loop(fn)
        dev_n, kern_n, enq_n = _device_us(fn)
        with _OverloadCensus():
            fn()  # 1 iter: record the actual aten overloads dispatched
        with _OverloadCensus() as oc:
            fn()
        overloads = dict(oc.counts)
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            with flag_gems.use_gems(include=[include]):
                reg_warning = any("No op to register" in str(w.message) for w in wlist)
                r_g, wall_g = _hot_loop(fn)
                dev_g, kern_g, enq_g = _device_us(fn)
        status, hit_kernels = _classify(kern_g, kern_n)
        if reg_warning:
            status = "unregistered (include did not match impl name)"
            hit_kernels = []
        entry = {
            "include": include,
            "input_desc": input_desc,
            "registration": "failed" if reg_warning else "ok",
            "overloads_dispatched": overloads,
            "native_enqueue_per_iter": round(enq_n, 1), "gems_enqueue_per_iter": round(enq_g, 1),
            "native_device_us": round(dev_n, 1), "gems_device_us": round(dev_g, 1),
            "device_ratio_gems_over_native": round(dev_g / max(dev_n, 1e-9), 2),
            "native_wall_us": round(wall_n * 1000, 1), "gems_wall_us": round(wall_g * 1000, 1),
            "wall_overhead_us_per_call": round((wall_g - wall_n) * 1000, 1),
            "bitwise_equal": sha16(r_n) == sha16(r_g),
            "hit_classification": status,
            "gems_only_kernels": hit_kernels,
            "native_key_kernels": dict(sorted(kern_n.items(), key=lambda kv: -kv[1])[:3]),
            "gems_key_kernels": dict(sorted(kern_g.items(), key=lambda kv: -kv[1])[:3]),
        }
        if status.startswith("no-hit") or status.startswith("unregistered"):
            entry["verdict"] = "待确认/淘汰：无命中证据，不构成有效 gems 对照"
        report["ops"][key] = entry
        print(f"{key:<22} include={include:<14} reg={'OK ' if not reg_warning else 'FAIL'} "
              f"dev n/g = {entry['native_device_us']:>7.1f}/{entry['gems_device_us']:>7.1f} us "
              f"(x{entry['device_ratio_gems_over_native']})  wall n/g = {entry['native_wall_us']:>7.1f}/{entry['gems_wall_us']:>7.1f} us "
              f"bitwise={entry['bitwise_equal']}  {status}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Op-level device-time + bitwise A/B for low-frequency FlagGems candidates at
training-representative shapes (issue #4 exploration: find low-frequency,
bitwise-consistent ops with stable revenue vs native AND gems_mul).

Method per candidate op:
  1. NATIVE baseline: run 30 hot iters under torch_npu.profiler -> per-iter
     device time (sum of device event durs / iters) + result bit pattern.
  2. FlagGems: same loop inside `use_gems(include=[op])` (scoped registration,
     destroyed on exit — global namespace stays clean).
  3. Report device-time ratio, wall-time ratio, and bitwise mismatch count.

Run: ASCEND_RT_VISIBLE_DEVICES=2 PYTHONPATH=/root/FlagGems/src \
     python3 scripts/probe_op_device_ab.py --out results/op_device_ab.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
import npuprof  # noqa: E402

DEV = "npu"
ITERS = 30

# candidate ops actually dispatched in the training micro (from the dispatch
# census) + their representative shapes/dtypes from the graph
def _mk_ops():
    torch.manual_seed(7)
    a32 = torch.randn(10, 1024, device=DEV, dtype=torch.float32)
    b32 = torch.randn(10, 1024, device=DEV, dtype=torch.float32)
    n32 = torch.randn(10, 1, device=DEV, dtype=torch.float32)
    logits = torch.randn(10, 40, device=DEV, dtype=torch.float32)
    target = torch.randint(0, 40, (10,), device=DEV, dtype=torch.int64)
    big = torch.randn(10, 454, 1024, device=DEV, dtype=torch.bfloat16)
    mask2d = torch.randn(10, 1, 454, 454, device=DEV, dtype=torch.bfloat16)
    cond = mask2d > 0
    return {
        # op_key: (include_name, fn, result_fn)
        "div.Tensor": ("div", lambda: a32 / n32),
        "log_softmax": ("log_softmax", lambda: torch._log_softmax(logits, -1, False)),
        "nll_loss_forward": ("nll_loss_forward",
                             lambda: torch.ops.aten.nll_loss_forward(logits, target, None, 0, -100)[0]),
        "tanh": ("tanh", lambda: torch.tanh(big)),
        "where.self": ("where", lambda: torch.where(cond, mask2d, torch.zeros_like(mask2d))),
        "clamp_min": ("clamp_min", lambda: b32.clamp_min(1e-6)),
        "neg": ("neg", lambda: b32.neg()),
        "linalg_vector_norm": ("linalg_vector_norm", lambda: torch.linalg.vector_norm(a32, dim=-1, keepdim=True)),
        "sum.dim_IntList": ("sum", lambda: torch.sum(mask2d, dim=3)),
    }


def _bits(t):
    return hashlib_sha16(t)


def hashlib_sha16(t):
    import hashlib
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def _hot_loop(fn, iters=ITERS):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
    torch.npu.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000 / iters
    return r, wall_ms


def _device_us(fn, iters=ITERS):
    ks = npuprof.profile_kernels(fn, iters=iters, warmup=3)
    # drop memory-management/metadata rows from the device total
    mm = ("free", "malloc", "allocation", "release", "notify", "event_wait",
          "computing", "communication", "memset", "memcpy", "sqe")
    filtered = sum(v for k, v in ks["device_dur_us_sum"].items() if not any(m in k.lower() for m in mm))
    return filtered / iters, {k: round(v / iters, 1) for k, v in ks["device_dur_us_sum"].items()
                              if not any(m in k.lower() for m in mm)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/op_device_ab.json")
    args = ap.parse_args()

    import flag_gems
    ops = _mk_ops()
    report = {"iters": ITERS, "ops": {}}
    for key, (include, fn) in ops.items():
        # native baseline (before any registration)
        r_n, wall_n = _hot_loop(fn)
        dev_n, kernels_n = _device_us(fn)
        # FlagGems scoped
        with flag_gems.use_gems(include=[include]):
            r_g, wall_g = _hot_loop(fn)
            dev_g, kernels_g = _device_us(fn)
        entry = {
            "include": include,
            "native_device_us": round(dev_n, 1), "gems_device_us": round(dev_g, 1),
            "device_ratio_gems_over_native": round(dev_g / max(dev_n, 1e-9), 2),
            "native_wall_us": round(wall_n * 1000, 1), "gems_wall_us": round(wall_g * 1000, 1),
            "bitwise_equal": _bits(r_n) == _bits(r_g),
            "native_kernels": dict(sorted(kernels_n.items(), key=lambda kv: -kv[1])[:3]),
            "gems_kernels": dict(sorted(kernels_g.items(), key=lambda kv: -kv[1])[:3]),
        }
        report["ops"][key] = entry
        print(f"{key:<22} dev n/g = {entry['native_device_us']:>8.1f}/{entry['gems_device_us']:>8.1f} us "
              f"(x{entry['device_ratio_gems_over_native']})  wall n/g = {entry['native_wall_us']:>7.1f}/{entry['gems_wall_us']:>7.1f} us  "
              f"bitwise={entry['bitwise_equal']}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

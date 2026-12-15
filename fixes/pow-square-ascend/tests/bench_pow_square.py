# Performance measurement for pow-square-ascend (FLAG-OP/flag-fixes issue #26).
#
# Steady-state device timing of (a) the single FP32 pow(x, 2) kernel and
# (b) the RMSNorm square->mean->rsqrt->mul->bf16 sequence, each with only
# pow_tensor_scalar registered on the FlagGems side vs a native-only process.
# Two-phase driver (separate processes, identical shapes, warmup excluded):
#
#   python3 bench_pow_square.py            # driver
#   python3 bench_pow_square.py --phase native <dump.json>
#   python3 bench_pow_square.py --phase gems   <dump.json>
#
# Performance is reported for information only — not a hard acceptance gate
# for this precision fix (issue condition 3).

import json
import os
import statistics
import subprocess
import sys
import time

import torch

WARMUP = 20
ITERS = 200
SHAPE = (1, 256, 1024)
EPS = 1e-6


def make_input():
    rng = torch.Generator().manual_seed(30)
    x = (torch.randn(SHAPE, generator=rng) / 64).bfloat16().float()
    x.flatten()[2331] = -0.0002288818359375
    return x


def time_op(fn):
    for _ in range(WARMUP):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(ITERS):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return {
        "p50_ms": statistics.median(times),
        "p95_ms": sorted(times)[int(ITERS * 0.95) - 1],
        "mean_ms": statistics.fmean(times),
        "iters": ITERS,
    }


def rmsnorm_block(x):
    x_f32 = x.to(torch.float32)
    var = x_f32.pow(2.0).mean(-1, keepdim=True)
    return (x_f32 * torch.rsqrt(var + EPS)).to(torch.bfloat16)


def run_phase(phase, dump_path):
    import torch_npu  # noqa: F401

    if phase == "gems":
        import flag_gems

        flag_gems.only_enable(include=["pow_tensor_scalar"])

    x = make_input().to("npu")
    out = {
        "pow_scalar_fp32": time_op(lambda: torch.pow(x, 2.0)),
        "mul_reference": time_op(lambda: x * x),
        "rmsnorm_block": time_op(lambda: rmsnorm_block(x)),
    }
    with open(dump_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"{phase} phase done:", json.dumps(out, indent=2))
    return 0


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--phase":
        return run_phase(sys.argv[2], sys.argv[3])

    budget = float(os.environ.get("FLAG_FIXES_COMMAND_TIMEOUT", "0") or 0)
    deadline = time.monotonic() + budget if budget > 0 else None
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ)
        dumps = {}
        for phase in ("native", "gems"):
            dump = os.path.join(tmp, f"bench-{phase}.json")
            timeout = None if deadline is None else max(1.0, deadline - time.monotonic())
            proc = subprocess.run(
                [sys.executable, __file__, "--phase", phase, dump],
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            print(f"--- {phase} phase rc={proc.returncode}")
            if proc.stdout:
                print(proc.stdout.strip())
            if proc.returncode != 0:
                print(proc.stderr[-4000:])
                return 1
            dumps[phase] = dump
        native = json.load(open(dumps["native"]))
        gems = json.load(open(dumps["gems"]))

    table = {}
    for key in native:
        n, g = native[key], gems[key]
        table[key] = {
            "native_p50_ms": n["p50_ms"],
            "gems_p50_ms": g["p50_ms"],
            "ratio_gems_over_native": round(g["p50_ms"] / n["p50_ms"], 4),
        }
    print(json.dumps(table, indent=2))
    json_path = os.environ.get("BENCH_JSON")
    if not json_path:
        json_path = os.path.join(tempfile.mkdtemp(prefix="pow-square-"), "bench-results.json")
        print(f"results JSON (transient): {json_path}")
    with open(json_path, "w") as f:
        json.dump({"table": table, "native": native, "gems": gems}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Caller-level validation for pow-square-ascend (FLAG-OP/flag-fixes issue #26).
#
# Reproduces the Qwen3-Embedding RMSNorm block where problem30 observed the
# deviation: BF16 hidden state -> FP32 -> pow(x, 2) -> mean(last dim) -> +eps
# -> rsqrt -> mul -> cast back to BF16. Only pow_tensor_scalar is registered,
# so every other stage runs natively and any divergence must come from the
# square. Stage-by-stage bitwise comparisons native vs FlagGems on identical
# upstream inputs; runs with the issue's fixed input plus 3 seeded inputs.
#
# Two-phase driver (native phase never imports flag_gems):
#   python3 test_pow_square_rmsnorm.py            # driver (default)
#   python3 test_pow_square_rmsnorm.py --phase native <dump.pt>
#   python3 test_pow_square_rmsnorm.py --phase gems   <dump.pt>

import json
import os
import subprocess
import sys
import time

import torch

EPS = 1e-6
SHAPE = (1, 256, 1024)


def inputs():
    out = []
    rng = torch.Generator().manual_seed(30)
    x = (torch.randn(SHAPE, generator=rng) / 64).bfloat16().float()
    x.flatten()[2331] = -0.0002288818359375
    out.append(("issue-fixed", x))
    for seed in (1, 2, 3):
        g = torch.Generator().manual_seed(seed)
        v = (torch.randn(SHAPE, generator=g) / 64).bfloat16().float()
        out.append((f"seed{seed}", v))
    return out


def rmsnorm_stages(x):
    x_f32 = x.to(torch.float32)
    square = x_f32.pow(2.0)
    mean = square.mean(-1, keepdim=True)
    rsq = torch.rsqrt(mean + EPS)
    y = (x_f32 * rsq).to(torch.bfloat16)
    return {"square": square, "mean": mean, "rsqrt": rsq, "final": y}


def run_phase_native(dump_path):
    import torch_npu  # noqa: F401

    out = {}
    for name, x in inputs():
        stages = {}
        for label, t in rmsnorm_stages(x.to("npu")).items():
            stages[label] = t.cpu().contiguous()
        out[name] = stages
    torch.save(out, dump_path)
    print("native phase done")
    return 0


def run_phase_gems(dump_path):
    import torch_npu  # noqa: F401
    import flag_gems

    flag_gems.only_enable(include=["pow_tensor_scalar"])
    out = {}
    for name, x in inputs():
        stages = {}
        for label, t in rmsnorm_stages(x.to("npu")).items():
            stages[label] = t.cpu().contiguous()
        out[name] = stages
    torch.save(out, dump_path)
    print("gems phase done")
    return 0


def stats(a, b):
    if a.dtype == torch.float32:
        bits, ref_bits = a.view(torch.int32), b.view(torch.int32)
    else:
        bits, ref_bits = a.view(torch.int16), b.view(torch.int16)
    ulp = (bits.to(torch.int64) - ref_bits.to(torch.int64)).abs()
    is_fp32 = a.dtype == torch.float32
    return {
        "elements": a.numel(),
        "bit_diff": int((a.view(torch.uint8) != b.view(torch.uint8)).sum()),
        "diff_elements": int((ulp != 0).sum()),
        "max_ulp": int(ulp.max()) if is_fp32 else None,
        "max_abs_diff": float((a.to(torch.float64) - b.to(torch.float64)).abs().max()),
    }


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--phase":
        phase, dump_path = sys.argv[2], sys.argv[3]
        fn = run_phase_native if phase == "native" else run_phase_gems
        return fn(dump_path)

    budget = float(os.environ.get("FLAG_FIXES_COMMAND_TIMEOUT", "0") or 0)
    deadline = time.monotonic() + budget if budget > 0 else None
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ)
        dumps = {}
        for phase in ("native", "gems"):
            dump = os.path.join(tmp, f"rmsnorm-{phase}.pt")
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
        natives = torch.load(dumps["native"], weights_only=False)
        gems = torch.load(dumps["gems"], weights_only=False)

    report = {}
    all_exact = True
    for name in natives:
        report[name] = {}
        for label in ("square", "mean", "rsqrt", "final"):
            st = stats(gems[name][label], natives[name][label])
            report[name][label] = st
            if st["diff_elements"] or st["bit_diff"]:
                all_exact = False
            print(f"{name}/{label}: {st}")

    summary = {
        "inputs": list(natives),
        "all_stages_bitwise_identical": all_exact,
        "final_bf16_bit_diff_total": sum(r["final"]["bit_diff"] for r in report.values()),
        "final_bf16_diff_elements_total": sum(r["final"]["diff_elements"] for r in report.values()),
    }
    print(json.dumps({"summary": summary}, indent=2))
    json_path = os.environ.get("RMSNORM_JSON")
    if not json_path:
        json_path = os.path.join(tempfile.mkdtemp(prefix="pow-square-"), "rmsnorm-results.json")
        print(f"results JSON (transient): {json_path}")
    with open(json_path, "w") as f:
        json.dump({"stages": report, "summary": summary}, f, indent=2)
    print("VERDICT:", "PASS" if all_exact else "DIVERGENCE-RECORDED", flush=True)
    # Divergences are recorded, not failed: pre-fix trees are expected to show
    # square-stage deviations; post-fix trees must be bitwise identical. The
    # acceptance check happens in the report by comparing before/after runs.
    return 0


if __name__ == "__main__":
    sys.exit(main())

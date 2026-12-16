# Caller-level validation for pow-square-ascend (FLAG-OP/flag-fixes issue #26).
#
# Reproduces the Qwen3-Embedding RMSNorm block where problem30 observed the
# deviation: BF16 hidden state -> FP32 -> pow(x, 2) -> mean(last dim) -> +eps
# -> rsqrt -> mul -> cast back to BF16. Only pow_tensor_scalar is registered,
# so every other stage runs natively and any divergence must come from the
# square. Stage-by-stage bitwise comparisons native vs FlagGems on identical
# upstream inputs.
#
# Two-phase driver (native phase never imports flag_gems):
#   python3 test_pow_square_rmsnorm.py                     # strict (default)
#   python3 test_pow_square_rmsnorm.py --record            # record-only
#   python3 test_pow_square_rmsnorm.py --phase native <dump.pt>
#   python3 test_pow_square_rmsnorm.py --phase gems   <dump.pt>
#
# Exit code (default strict): 0 iff, for the COMPLETE expected matrix
# (EXPECTED_INPUTS x EXPECTED_STAGES = 4 x 4 = 16 items), every item exists on
# BOTH sides with matching shape/dtype and is bitwise identical. Missing whole
# groups, missing stages, empty sides, shape/dtype mismatches or bitwise
# differences all exit 1, and the failure strings name side:input:stage:reason
# (review round 3, item 1: the verdict must not iterate only over returned
# keys — a jointly-missing group or empty side can never pass silently).
# --record collects divergence details and exits 0 — explicit opt-in for
# collecting evidence on an unpatched tree; verify uses the strict default.
#
# Failure-injection mode (--inject stage=<square|mean|rsqrt|final>, harness
# self-test only): perturbs the FlagGems-side stage output of the issue-fixed
# input by 1 ULP before comparison, simulating a broken implementation at that
# stage boundary (flag_gems itself is NOT modified) and proving the strict
# verdict rejects each stage.

import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness_verdict import EXPECTED_INPUTS, EXPECTED_STAGES, rmsnorm_verdict  # noqa: E402

EPS = 1e-6
SHAPE = (1, 256, 1024)


def parse_args(argv):
    record = "--record" in argv
    inject = None
    if "--inject" in argv:
        spec = argv[argv.index("--inject") + 1]
        assert spec.startswith("stage="), spec
        inject = spec.split("=", 1)[1]
        assert inject in EXPECTED_STAGES, inject
    return record, inject


# injection/record settings must reach the phase subprocesses; the driver
# forwards them via environment (the --phase invocation does not re-parse
# the top-level flags).
RECORD = "--record" in sys.argv or os.environ.get("POWSQUARE_RECORD") == "1"
INJECT = None
if "--inject" in sys.argv:
    INJECT = parse_args(sys.argv)[1]
INJECT = INJECT or os.environ.get("POWSQUARE_INJECT") or None
if INJECT is not None:
    assert INJECT in EXPECTED_STAGES, INJECT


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
    assert [n for n, _ in out] == list(EXPECTED_INPUTS)
    return out


def rmsnorm_stages(x):
    x_f32 = x.to(torch.float32)
    square = x_f32.pow(2.0)
    mean = square.mean(-1, keepdim=True)
    rsq = torch.rsqrt(mean + EPS)
    y = (x_f32 * rsq).to(torch.bfloat16)
    stages = {"square": square, "mean": mean, "rsqrt": rsq, "final": y}
    assert sorted(stages) == sorted(EXPECTED_STAGES)
    return stages


def perturb_1ulp(t):
    out = t.clone().contiguous()
    if out.dtype == torch.float32:
        flat = out.view(torch.int32).flatten()
    else:
        flat = out.view(torch.int16).flatten()
    flat[0] += 1
    return out


def run_phase_native(dump_path):
    import torch_npu  # noqa: F401

    out = {}
    for name, x in inputs():
        out[name] = {k: t.cpu().contiguous() for k, t in rmsnorm_stages(x.to("npu")).items()}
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
            t = t.cpu().contiguous()
            if INJECT is not None and name == "issue-fixed" and label == INJECT:
                t = perturb_1ulp(t)
                print(f"INJECTION applied at stage={label} (input issue-fixed)")
            stages[label] = t
        out[name] = stages
    torch.save(out, dump_path)
    print("gems phase done")
    return 0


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
        env["POWSQUARE_INJECT"] = INJECT or ""
        env["POWSQUARE_RECORD"] = "1" if RECORD else ""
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

    ok, failures, report = rmsnorm_verdict(natives, gems)
    for key, st in report.items():
        print(f"{key}: {st}")

    summary = {
        "expected_inputs": list(EXPECTED_INPUTS),
        "expected_stages": list(EXPECTED_STAGES),
        "expected_items": len(EXPECTED_INPUTS) * len(EXPECTED_STAGES),
        "evaluated_items": len(report),
        "injection": INJECT,
        "record_mode": RECORD,
        "missing_or_mismatch_failures": sorted(failures),
        "final_bf16_bit_diff_total": sum(
            r["bit_diff"] for k, r in report.items() if k.endswith("/final")
        ),
        "final_bf16_diff_elements_total": sum(
            r["diff_elements"] for k, r in report.items() if k.endswith("/final")
        ),
        "all_stages_bitwise_identical": ok,
    }
    print(json.dumps({"summary": summary}, indent=2))
    json_path = os.environ.get("RMSNORM_JSON")
    if not json_path:
        json_path = os.path.join(tempfile.mkdtemp(prefix="pow-square-"), "rmsnorm-results.json")
        print(f"results JSON (transient): {json_path}")
    with open(json_path, "w") as f:
        json.dump({"stages": report, "summary": summary}, f, indent=2)

    strict_fail = bool(failures)
    if RECORD:
        print(
            "VERDICT: RECORD-MODE (divergences recorded, exit 0 by explicit opt-in)"
            if strict_fail
            else "VERDICT: PASS (bitwise aligned)",
            flush=True,
        )
        return 0
    print(
        "VERDICT: PASS (bitwise aligned)"
        if not strict_fail
        else f"VERDICT: FAIL (failures: {sorted(failures)})",
        flush=True,
    )
    return 0 if not strict_fail else 1


if __name__ == "__main__":
    sys.exit(main())

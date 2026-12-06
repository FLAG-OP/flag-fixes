"""Before/after baseline with automatic pass/fail judgement (review goals).

Runs ONE fixed workload — attention (1, 16, 77, 80) fp32 causal (the
MetaCLIP-2 Huge fault shape) and mm 257x1280x3840 fp32 — and JUDGES the
run against the expected mode, so a silent loss of the protection fails
the run instead of returning 0.

Modes (--expect is required for judging):

- ``before``  unpatched baseline 0d95c209: over-limit candidates are
  benchmarked, LAUNCHED and rejected by the driver at launch stage
  (clean ``OutOfResources`` on driver 1.5.1 — the formal software
  baseline).  Criteria: >=1 launch-stage shared-memory OutOfResources
  for EACH target op (_attn_fwd AND mm_kernel_general), 0 preflight
  skips, forward finite.
- ``after``   patched: over-limit candidates are skipped BEFORE launch.
  Criteria: 0 launch-stage OutOfResources, >=1 preflight skip for EACH
  target op, forward finite within tolerance (attn <= 1e-5, mm <= 1e-3).
- ``cachehit`` patched, same FLAGGEMS_CACHE_DIR as a previous ``after``
  run: no re-benchmark of the TARGET ops.  Criteria: 0 ``autotuning for
  function _attn_fwd/mm_kernel_general finished`` lines (other ops such
  as mul_scalar_kernel may still tune), 0 OutOfResources, forward
  finite within tolerance.

Without ``--expect`` the script only COLLECTS the baseline log (prints
``BASELINE`` markers, exit 0 on finite forward); judging is skipped and
said so explicitly.

CPU re-validation of the judge criteria over archived logs:
``python3 tests/before_after_baseline.py --judge-from-log LOG --expect MODE``
parses an archived run log instead of running the workload (no device
needed).  tests/test_baseline_judge.py exercises this with the archived
before log as the negative example and the after/cachehit logs as
positive examples.

Exit codes: 0 ok, 1 workload or criterion failure, 2 environment
missing (no triton/flag_gems/device) — distinguishable for `verify`.
"""

import argparse
import io
import logging
import os
import sys

import faulthandler

# Never hang a verification run: dump all thread tracebacks and exit if
# the workload stalls (device/runtime issues surface as silent polls).
# PPU ppu-llc may legitimately spend several minutes per fp32 artifact,
# so the stall budget is generous.
faulthandler.dump_traceback_later(3300, exit=True)

os.environ.setdefault("TRITON_PRINT_AUTOTUNING", "1")

TOLERANCE = {"attn": 1e-5, "mm": 1e-3}
TARGET_OPS = ("_attn_fwd", "mm_kernel_general")


class _Tee(io.TextIOBase):
    """Write-through capture of stdout so the run log can be judged."""

    def __init__(self, original):
        self._original = original
        self.captured = io.StringIO()

    def write(self, s):
        self._original.write(s)
        self._original.flush()
        self.captured.write(s)
        return len(s)

    def flush(self):
        self._original.flush()


class _LogCollector(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(f"{record.levelname}:{record.name}:{record.getMessage()}")


def judge(log_text, mode, patched, attn_diff, mm_diff):
    """Return (ok, reasons) for an archived/collected run log."""
    reasons = []
    # Patched status is part of the verdict, not just a live-run check:
    # offline replays must reach the same conclusion.
    if mode in ("after", "cachehit") and patched is not True:
        reasons.append(
            f"{mode}-mode requires an explicit 'BASELINE patched=True' "
            f"marker, got {patched!r}"
        )
    if mode == "before" and patched is not False:
        reasons.append(
            f"before-mode requires an explicit 'BASELINE patched=False' "
            f"marker, got {patched!r}"
        )
    # Attribute each launch-stage OutOfResources line to the op being
    # benchmarked (the op name is on the preceding "Autotuning kernel
    # <op> with config ..." line, not on the OOR line itself).
    oor_ops = []
    current_op = None
    bench_finished = {op: 0 for op in TARGET_OPS}
    for line in log_text.splitlines():
        if line.startswith("Autotuning kernel "):
            current_op = line.split("Autotuning kernel ", 1)[1].split(" with config", 1)[0].strip()
        elif "Autotuning failed with out of resource: shared memory" in line:
            oor_ops.append(current_op)
        elif f"autotuning for function " in line and " finished" in line:
            for op in TARGET_OPS:
                if f"autotuning for function {op} finished" in line:
                    bench_finished[op] += 1
    skips = [
        line
        for line in log_text.splitlines()
        if "Skip autotuning config" in line
    ]

    if mode == "before":
        if patched:
            reasons.append("before-mode run must use the UNPATCHED baseline")
        for op in TARGET_OPS:
            if op not in oor_ops:
                reasons.append(
                    f"before-mode expects >=1 launch-stage shared-memory "
                    f"OutOfResources for {op}, got 0"
                )
        if skips:
            reasons.append(f"before-mode expects 0 preflight skips, got {len(skips)}")
    elif mode == "after":
        if not patched:
            reasons.append("after-mode run must be PATCHED")
        if oor_ops:
            reasons.append(
                f"after-mode expects 0 launch-stage OutOfResources, got {len(oor_ops)}"
            )
        for op in TARGET_OPS:
            if not any(op in line for line in skips):
                reasons.append(
                    f"after-mode expects >=1 preflight skip for {op}, got 0"
                )
    elif mode == "cachehit":
        for op in TARGET_OPS:
            if bench_finished[op]:
                reasons.append(
                    f"cachehit-mode expects no re-benchmark of {op}, "
                    f"got {bench_finished[op]} autotune runs"
                )
        if oor_ops:
            reasons.append(
                f"cachehit-mode expects 0 launch-stage OutOfResources, got {len(oor_ops)}"
            )
    else:
        reasons.append(f"unknown mode {mode!r}")

    if attn_diff is None or mm_diff is None:
        reasons.append("forward results missing (workload did not complete)")
    else:
        # NaN/inf "errors" must fail explicitly, not compare against a
        # tolerance (a nan silently passed before this check).
        import math

        for name, diff, tol in (
            ("attention", attn_diff, TOLERANCE["attn"]),
            ("mm", mm_diff, TOLERANCE["mm"]),
        ):
            if not math.isfinite(diff):
                reasons.append(
                    f"{name} diff must be a finite number, got {diff!r}"
                )
            elif diff > tol:
                reasons.append(
                    f"{name} diff {diff:.3e} > tolerance {tol:.0e}"
                )
    return (not reasons), reasons


def _extract_forward(log_text):
    attn_diff = mm_diff = None
    for line in log_text.splitlines():
        if "BASELINE attn forward_ok=" in line:
            attn_diff = float(line.split("max_diff_vs_cpu=")[1])
            if "forward_ok=False" in line:
                attn_diff = float("inf")
        elif "BASELINE mm forward_ok=" in line:
            mm_diff = float(line.split("max_diff_vs_cpu=")[1])
            if "forward_ok=False" in line:
                mm_diff = float("inf")
    return attn_diff, mm_diff


def _extract_patched(log_text):
    for line in log_text.splitlines():
        if line.startswith("BASELINE patched="):
            return line.split("=", 1)[1].strip() == "True"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expect",
        choices=["before", "after", "cachehit"],
        default=None,
        help="judge the run against this mode (omit = collection only)",
    )
    parser.add_argument(
        "--judge-from-log",
        default=None,
        help="CPU re-validation: judge an archived run log instead of running",
    )
    args = parser.parse_args()

    if args.judge_from_log:
        with open(args.judge_from_log) as f:
            log_text = f.read()
        patched = _extract_patched(log_text)
        attn_diff, mm_diff = _extract_forward(log_text)
        ok, reasons = judge(log_text, args.expect, patched, attn_diff, mm_diff)
        print(f"JUDGE mode={args.expect} log={args.judge_from_log} patched={patched}")
        print(f"JUDGE attn_diff={attn_diff} mm_diff={mm_diff}")
        for r in reasons:
            print(f"JUDGE FAIL: {r}")
        print(f"JUDGE VERDICT: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1

    try:
        import torch
        import triton
    except Exception as exc:  # environment without triton/torch
        print(f"SKIP: triton/torch unavailable: {exc}", flush=True)
        sys.exit(2)

    try:
        import flag_gems
        import importlib

        libentry = importlib.import_module("flag_gems.utils.libentry")
    except Exception as exc:  # environment without flag_gems
        print(f"SKIP: flag_gems unavailable: {exc}", flush=True)
        sys.exit(2)

    if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
        print("SKIP: no CUDA/PPU device available", flush=True)
        sys.exit(2)

    patched = hasattr(libentry.LibTuner, "_exceeds_device_shared_memory")
    props = triton.runtime.driver.active.utils.get_device_properties(
        triton.runtime.driver.active.get_current_device()
    )
    max_shared = props.get("max_shared_mem", 0)

    print(f"BASELINE patched={patched}", flush=True)
    print(f"BASELINE flaggems={flag_gems.__version__}", flush=True)
    print(
        f"BASELINE device={torch.cuda.get_device_name(0)} max_shared_mem={max_shared}",
        flush=True,
    )
    print("BASELINE shape=(1, 16, 77, 80) dtype=float32 causal=True", flush=True)
    if args.expect is None:
        print(
            "BASELINE NOTE: no --expect given, collection only (no protection "
            "judgement); guard and PPU repro carry the automated verdicts",
            flush=True,
        )
    elif args.expect == "before" and patched:
        print("BASELINE FAIL: --expect before but the tree is PATCHED", flush=True)
        sys.exit(1)
    elif args.expect in ("after", "cachehit") and not patched:
        print("BASELINE FAIL: --expect after/cachehit but the tree is UNPATCHED", flush=True)
        sys.exit(1)

    tee = _Tee(sys.stdout)
    collector = _LogCollector()
    logging.getLogger().addHandler(collector)
    sys.stdout = tee
    try:
        flag_gems.enable()
        torch.set_default_device("cuda:0")
        torch.manual_seed(0)

        # The failing shape: MetaCLIP-2 Huge text tower, head_dim=80, S=77.
        qkv = torch.randn(1, 77, 3, 16, 80)
        q, k, v = (
            t.permute(0, 2, 1, 3) for t in (qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2])
        )
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        torch.cuda.synchronize()
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.cpu(), k.cpu(), v.cpu(), is_causal=True
        )
        attn_diff = (out.cpu() - ref).abs().max().item()
        attn_ok = bool(torch.isfinite(out).all().item())
    finally:
        sys.stdout = tee._original
        logging.getLogger().removeHandler(collector)

    print(f"BASELINE attn forward_ok={attn_ok} max_diff_vs_cpu={attn_diff:.3e}", flush=True)

    collector2 = _LogCollector()
    logging.getLogger().addHandler(collector2)
    tee2 = _Tee(sys.stdout)
    sys.stdout = tee2
    try:
        # mm (the #9402 cold-autotune scenario): 257x1280x3840 fp32.
        x2 = torch.randn(257, 1280)
        w2 = torch.randn(3840, 1280)
        out2 = torch.matmul(x2, w2.t())
        torch.cuda.synchronize()
        ref2 = x2.cpu() @ w2.cpu().t()
        mm_diff = (out2.cpu() - ref2).abs().max().item()
        mm_ok = bool(torch.isfinite(out2).all().item())
    finally:
        sys.stdout = tee2._original
        logging.getLogger().removeHandler(collector2)

    print(f"BASELINE mm forward_ok={mm_ok} max_diff_vs_cpu={mm_diff:.3e}", flush=True)
    print("BASELINE DONE", flush=True)

    if args.expect is None:
        return 0 if (attn_ok and mm_ok) else 1

    #Judge over the combined captured output of this very run.
    run_text = tee.captured.getvalue() + "\n".join(collector.records) + "\n" + \
        tee2.captured.getvalue() + "\n".join(collector2.records)
    # re-run judge on a log-shaped view: markers from this process
    log_view = (
        f"BASELINE patched={patched}\n" + run_text
    )
    # re-attach the forward markers so _extract_forward works on log_view
    log_view += f"\nBASELINE attn forward_ok={attn_ok} max_diff_vs_cpu={attn_diff:.3e}\n"
    log_view += f"\nBASELINE mm forward_ok={mm_ok} max_diff_vs_cpu={mm_diff:.3e}\n"
    ok, reasons = judge(log_view, args.expect, patched, attn_diff, mm_diff)
    for r in reasons:
        print(f"BASELINE JUDGE FAIL: {r}", flush=True)
    print(f"BASELINE JUDGE VERDICT: {'PASS' if ok else 'FAIL'}", flush=True)
    if not (attn_ok and mm_ok):
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

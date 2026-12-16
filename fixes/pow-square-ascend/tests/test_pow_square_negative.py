# Harness negative self-test for pow-square-ascend (issue #26 review rounds
# 1+3, "确认 verify 能拒绝").
#
# The acceptance harnesses (repro / rmsnorm / regression) must FAIL when the
# implementation misbehaves and PASS only on a bitwise-aligned tree. This
# script proves the rejection wiring by running the real harness scripts as
# subprocesses with observation-layer injections (flag_gems is NOT modified):
#
#   scenario                       harness                      expected exit
#   ---------------------------------------------------------------------------
#   baseline (healthy tree)        repro                        0
#   baseline (healthy tree)        rmsnorm (strict)             0
#   only-2.0-broken                repro --inject 2.0-only      != 0
#     + int 2 must stay bitwise clean (mismatch=0, max_ulp=0)
#     + float 2.0 must show exactly mismatch=1, max_ulp=1
#     + FAIL reason must name ONLY the 2.0 deviation
#   target kernel not hit          repro --inject routing-missing  != 0
#     + FAIL reason must name the routing miss (not a numeric deviation)
#   intermediate stage broken      rmsnorm --inject stage=mean     != 0
#   final stage broken             rmsnorm --inject stage=final    != 0
#   record mode opt-in             rmsnorm --inject stage=mean --record  0
#   offline verdict regressions    test_harness_verdict_offline.py 0
#     (CPU-only; covers missing groups/empty sides/missing stages, routing
#      table escapes and in-place returns_input without an NPU)
#
# Injections perturb the observation layer only: the 2.0-only case corrupts
# the FlagGems pow(2.0) result by 1 ULP (int 2 untouched — injection is
# scoped to type(exponent) is float), the stage cases corrupt the
# FlagGems-side stage output of the issue-fixed input by 1 ULP, and
# routing-missing drops the square kernel from the collected profiler
# routing. A healthy tree passes every baseline; every injected scenario
# must be rejected (non-zero) with the SPECIFIC failure named — otherwise
# the harness would accept broken implementations and verify could not be
# trusted.
#
# Run on the patched target tree with PYTHONPATH=<FlagGems src root>.

import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.path.join(HERE, "repro_pow_square.py")
RMSNORM = os.path.join(HERE, "test_pow_square_rmsnorm.py")
OFFLINE = os.path.join(HERE, "test_harness_verdict_offline.py")


def run(script, *args, timeout=None):
    env = dict(os.environ)
    proc = subprocess.run(
        [sys.executable, script, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc


def parse_repro_case(stdout, name):
    m = re.search(
        re.escape(name) + r": mismatch=(\d+)/\d+ max_ulp=(\d+)",
        stdout,
    )
    return (int(m.group(1)), int(m.group(2))) if m else None


def repro_reasons(stdout):
    m = re.search(r"VERDICT: FAIL \(([^)]*)\)", stdout)
    return [r.strip() for r in m.group(1).split(",")] if m else []


EXPECTATIONS = [
    ("baseline-repro", REPRO, (), 0, None),
    ("baseline-rmsnorm-strict", RMSNORM, (), 0, None),
    (
        "inject-2.0-only",
        REPRO,
        ("--inject", "2.0-only"),
        1,
        lambda proc: _check_2_0_only(proc),
    ),
    (
        "inject-routing-missing",
        REPRO,
        ("--inject", "routing-missing"),
        1,
        lambda proc: _check_routing_missing(proc),
    ),
    ("inject-stage-mean", RMSNORM, ("--inject", "stage=mean"), 1, None),
    ("inject-stage-final", RMSNORM, ("--inject", "stage=final"), 1, None),
    ("record-mode-opt-in", RMSNORM, ("--inject", "stage=mean", "--record"), 0, None),
    ("offline-verdict-regressions", OFFLINE, (), 0, None),
]


def _check_2_0_only(proc):
    """int 2 bitwise clean; float 2.0 exactly 1 element / 1 ULP; reason only 2.0."""
    checks = []
    case2 = parse_repro_case(proc.stdout, "flaggems pow 2")
    case20 = parse_repro_case(proc.stdout, "flaggems pow 2.0")
    checks.append(("int2 mismatch==0 max_ulp==0", case2 == (0, 0)))
    checks.append(("float2.0 mismatch==1 max_ulp==1", case20 == (1, 1)))
    reasons = repro_reasons(proc.stdout)
    checks.append(("reason names 2.0 deviation", "flaggems pow 2.0 deviation" in reasons))
    checks.append(("reason does NOT name int-2 deviation", "flaggems pow 2 deviation" not in reasons))
    checks.append(("reason count exactly 1", len(reasons) == 1))
    return checks


def _check_routing_missing(proc):
    """Failure must be the routing miss, not a numeric deviation: the patched
    tree's numbers stay bitwise exact (mismatch=0) — only the routing
    observation was stripped, so the FAIL reason must name routing alone."""
    reasons = repro_reasons(proc.stdout)
    checks = [
        ("reason names square kernel miss", "square kernel not hit for exp=2" in reasons),
        ("reason does NOT name numeric deviation", not any("deviation" in r for r in reasons)),
    ]
    case2 = parse_repro_case(proc.stdout, "flaggems pow 2")
    checks.append(("int 2 numbers stay bitwise exact (0,0)", case2 == (0, 0)))
    return checks


budget = float(os.environ.get("FLAG_FIXES_COMMAND_TIMEOUT", "0") or 0)
deadline = time.monotonic() + budget if budget > 0 else None

results = []
all_ok = True
for name, script, args, expected, extra in EXPECTATIONS:
    timeout = None if deadline is None else max(60.0, deadline - time.monotonic())
    try:
        proc = run(script, *args, timeout=timeout)
        rc = proc.returncode
        ok = rc == expected
        detail = ""
        if extra is not None:
            sub_checks = extra(proc)
            detail = "; ".join(f"{label}={'OK' if passed else 'BAD'}" for label, passed in sub_checks)
            ok = ok and all(passed for _, passed in sub_checks)
        elif expected != 0:
            ok = ok and ("FAIL" in proc.stdout)
    except subprocess.TimeoutExpired:
        rc, ok, detail, proc = None, False, "timeout", None
    results.append({"scenario": name, "args": list(args), "exit": rc, "expected": expected, "pass": ok, "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL':>4}] {name}: exit={rc} expected={expected}" + (f" [{detail}]" if detail else ""), flush=True)
    if proc is not None and not ok:
        tail = (proc.stdout or "")[-1000:]
        print("  stdout tail:", tail.replace("\n", " | ")[:700])
        print("  stderr tail:", (proc.stderr or "")[-500:].replace("\n", " | "))
    all_ok &= ok

print(json.dumps({"results": results, "all_ok": all_ok}, indent=2))
print("VERDICT:", "PASS (rejections wired correctly)" if all_ok else "FAIL (harness accepts a broken scenario)", flush=True)
sys.exit(0 if all_ok else 1)

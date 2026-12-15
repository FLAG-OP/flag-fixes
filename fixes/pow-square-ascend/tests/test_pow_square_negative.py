# Harness negative self-test for pow-square-ascend (issue #26 review round 1,
# priority item 1: "确认 verify 能拒绝").
#
# The acceptance harnesses (repro / rmsnorm) must FAIL when the implementation
# misbehaves and PASS only on a bitwise-aligned tree. This script proves the
# rejection wiring end-to-end by running the real harness scripts as
# subprocesses with observation-layer injections (flag_gems is NOT modified):
#
#   scenario                       harness                expected exit
#   ---------------------------------------------------------------------------
#   baseline (healthy tree)        repro                  0
#   baseline (healthy tree)        rmsnorm (strict)       0
#   only-2.0-broken                repro --inject 2.0-only        != 0
#   target kernel not hit          repro --inject routing-missing != 0
#   intermediate stage broken      rmsnorm --inject stage=mean    != 0
#   final stage broken             rmsnorm --inject stage=final   != 0
#   record mode opt-in             rmsnorm --inject stage=mean --record  0
#
# Injections perturb the observation layer only: the 2.0-only case corrupts
# the FlagGems pow(2.0) result by 1 ULP, the stage cases corrupt the
# FlagGems-side stage output of the issue-fixed input by 1 ULP, and
# routing-missing drops the square kernel from the collected profiler routing.
# A healthy tree passes every baseline; every injected scenario must be
# rejected (non-zero) — otherwise the harness would accept broken
# implementations (false negative) and verify could not be trusted.
#
# Run on the patched target tree with PYTHONPATH=<FlagGems src root>.

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.path.join(HERE, "repro_pow_square.py")
RMSNORM = os.path.join(HERE, "test_pow_square_rmsnorm.py")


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


EXPECTATIONS = [
    ("baseline-repro", REPRO, (), 0),
    ("baseline-rmsnorm-strict", RMSNORM, (), 0),
    ("inject-2.0-only", REPRO, ("--inject", "2.0-only"), 1),
    ("inject-routing-missing", REPRO, ("--inject", "routing-missing"), 1),
    ("inject-stage-mean", RMSNORM, ("--inject", "stage=mean"), 1),
    ("inject-stage-final", RMSNORM, ("--inject", "stage=final"), 1),
    ("record-mode-opt-in", RMSNORM, ("--inject", "stage=mean", "--record"), 0),
]

budget = float(os.environ.get("FLAG_FIXES_COMMAND_TIMEOUT", "0") or 0)
deadline = time.monotonic() + budget if budget > 0 else None

results = []
all_ok = True
for name, script, args, expected in EXPECTATIONS:
    timeout = None if deadline is None else max(60.0, deadline - time.monotonic())
    try:
        proc = run(script, *args, timeout=timeout)
        rc = proc.returncode
        marker_ok = True
        if expected != 0:
            marker_ok = "FAIL" in proc.stdout
        ok = rc == expected and marker_ok
    except subprocess.TimeoutExpired:
        rc, marker_ok, proc, ok = None, False, None, False
    results.append({"scenario": name, "args": list(args), "exit": rc, "expected": expected, "pass": ok})
    print(f"[{'PASS' if ok else 'FAIL':>4}] {name}: exit={rc} expected={expected} fail-marker={marker_ok}", flush=True)
    if proc is not None and not ok:
        tail = (proc.stdout or "")[-800:]
        print("  stdout tail:", tail.replace("\n", " | ")[:600])
        print("  stderr tail:", (proc.stderr or "")[-500:].replace("\n", " | "))
    all_ok &= ok

import json

print(json.dumps({"results": results, "all_ok": all_ok}, indent=2))
print("VERDICT:", "PASS (rejections wired correctly)" if all_ok else "FAIL (harness accepts a broken scenario)", flush=True)
sys.exit(0 if all_ok else 1)

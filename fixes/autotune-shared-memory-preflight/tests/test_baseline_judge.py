"""CPU validation of the before/after baseline judge criteria (review).

Uses the ARCHIVED PPU run logs in results/ — no device needed:

- negative example: the before (unpatched) run log must FAIL the
  after-mode criteria (it has launch-stage OutOfResources and no
  preflight skips) — proving the judge detects a lost protection
  instead of returning 0 on any finite forward;
- positive examples: the after log passes after-mode criteria, the
  cachehit log passes cachehit-mode criteria, the before log passes
  before-mode criteria;
- the after log must also FAIL cachehit-mode criteria (target ops were
  re-benchmarked there).

Exit codes: 0 pass / 1 failure / 2 missing archived logs (SKIP).
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.join(HERE, "before_after_baseline.py")
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results"))

LOGS = {
    "before": os.path.join(RESULTS, "baseline_before_run.log"),
    "after": os.path.join(RESULTS, "baseline_after_run.log"),
    "cachehit": os.path.join(RESULTS, "baseline_after_cachehit_run.log"),
}


def main() -> int:
    missing = [p for p in LOGS.values() if not os.path.exists(p)]
    if missing:
        print(f"SKIP: archived logs missing: {missing}")
        return 2

    def run(mode, log):
        proc = subprocess.run(
            [sys.executable, BASELINE, "--expect", mode, "--judge-from-log", log],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return proc.returncode, proc.stdout

    code, out = run("after", LOGS["before"])
    assert code == 1, f"before log must FAIL after-mode criteria, exit={code}\n{out}"
    assert "OutOfResources" in out, f"failure must name the violated criterion\n{out}"
    print("PASS negative example: before (unpatched) log fails after-mode criteria")

    code, out = run("after", LOGS["after"])
    assert code == 0, f"after log must PASS after-mode criteria, exit={code}\n{out}"
    assert "JUDGE VERDICT: PASS" in out
    print("PASS after log passes after-mode criteria (0 OOR, skips for both target ops)")

    code, out = run("before", LOGS["before"])
    assert code == 0, f"before log must PASS before-mode criteria, exit={code}\n{out}"
    assert "JUDGE VERDICT: PASS" in out
    print("PASS before log passes before-mode criteria (OOR for both target ops)")

    code, out = run("cachehit", LOGS["cachehit"])
    assert code == 0, f"cachehit log must PASS cachehit-mode criteria, exit={code}\n{out}"
    assert "JUDGE VERDICT: PASS" in out
    print("PASS cachehit log passes cachehit-mode criteria (no target-op re-benchmark)")

    code, out = run("cachehit", LOGS["after"])
    assert code == 1, f"after log must FAIL cachehit-mode criteria, exit={code}\n{out}"
    assert "no re-benchmark" in out
    print("PASS negative example: after (full-autotune) log fails cachehit-mode criteria")

    # ------------------------------------------------------------------
    # Review follow-up: tampered-log counterexamples (both must exit 1).
    # ------------------------------------------------------------------
    import shutil
    import tempfile

    tmp = tempfile.mkdtemp()

    def tamper(src, replacements):
        text = open(src).read()
        for old, new in replacements:
            assert old in text, f"marker {old!r} not in {src}"
            text = text.replace(old, new)
        dst = os.path.join(tmp, os.path.basename(src))
        with open(dst, "w") as f:
            f.write(text)
        return dst

    # Class 1: a non-finite error (nan with forward_ok=True) must fail the
    # tolerance check instead of comparing nan > tol (which is False).
    nan_log = tamper(
        LOGS["after"],
        [("BASELINE attn forward_ok=True max_diff_vs_cpu=4.768e-07",
          "BASELINE attn forward_ok=True max_diff_vs_cpu=nan")],
    )
    code, out = run("after", nan_log)
    assert code == 1, f"nan attention diff must FAIL, exit={code}\n{out}"
    assert "must be a finite number" in out, f"must name the isfinite criterion\n{out}"
    print("PASS negative example: nan attention diff fails after-mode criteria")

    # Class 2: the patched marker is part of the verdict. A cachehit replay
    # with patched=False — or with the marker deleted — must fail; so must
    # a before replay claiming patched=True.
    fake_log = tamper(LOGS["cachehit"], [("BASELINE patched=True", "BASELINE patched=False")])
    code, out = run("cachehit", fake_log)
    assert code == 1, f"cachehit replay with patched=False must FAIL, exit={code}\n{out}"
    assert "patched=True" in out
    print("PASS negative example: cachehit replay claiming patched=False fails")

    stripped_log = tamper(LOGS["cachehit"], [("BASELINE patched=True\n", "")])
    code, out = run("cachehit", stripped_log)
    assert code == 1, f"cachehit replay without a patched marker must FAIL, exit={code}\n{out}"
    assert "patched=True" in out
    print("PASS negative example: cachehit replay missing the patched marker fails")

    fake_before = tamper(LOGS["before"], [("BASELINE patched=False", "BASELINE patched=True")])
    code, out = run("before", fake_before)
    assert code == 1, f"before replay claiming patched=True must FAIL, exit={code}\n{out}"
    assert "patched=False" in out
    print("PASS negative example: before replay claiming patched=True fails")

    print("ALL BASELINE JUDGE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

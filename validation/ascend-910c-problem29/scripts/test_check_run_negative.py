"""Regression self-tests for check_run.py (review round 1, item 1).

Runs check_run.py against mutated copies of THIS run's archive:
  - pristine copy                -> must pass (no false positives);
  - a phase record flipped to rc=23 (all-subcommands-failed scenario)
                                 -> must fail, naming that phase;
  - one performance rep file removed (2-process table scenario)
                                 -> must fail, naming the missing rep;
  - one op's samples truncated below 30
                                 -> must fail with the sample-count error.

Exit 0 only if all cases behave as declared.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
args = ap.parse_args()
ROOT = os.path.abspath(args.root)
HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = os.path.join(HERE, "check_run.py")


def make_fixture(tmp):
    fix = os.path.join(tmp, "fixture")
    os.makedirs(fix)
    shutil.copytree(os.path.join(ROOT, "results"), os.path.join(fix, "results"))
    os.makedirs(os.path.join(fix, "logs"))
    shutil.copy2(os.path.join(ROOT, "logs", "phase_rc.jsonl"), os.path.join(fix, "logs", "phase_rc.jsonl"))
    for log in (
        "probe7_platform_blockers.log",
        "probe8_ddp_gems_full.log",
        "small_gems_full_baseline_r1.log", "small_gems_full_baseline_r2.log", "small_gems_full_baseline_r3.log",
        "small_gems_full_candidate_r1.log", "small_gems_full_candidate_r2.log", "small_gems_full_candidate_r3.log",
        "repro_gelu_transposed.log", "repro_gelu_transposed_candidate.log",
    ):
        src = os.path.join(ROOT, "logs", log)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(fix, "logs", log))
    return fix


def run_check(fix):
    p = subprocess.run([sys.executable, CHECK, "--root", fix], capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout + p.stderr


def mutate_phase_rc(fix, phase="perf_native_r1", new_rc=23):
    path = os.path.join(fix, "logs", "phase_rc.jsonl")
    lines = []
    for line in open(path):
        rec = json.loads(line)
        if rec.get("name") == phase:
            rec["rc"] = new_rc
            rec["ok"] = 0
        lines.append(json.dumps(rec, separators=(",", ":")))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def remove_rep(fix, name="perf_native_r3.json"):
    os.unlink(os.path.join(fix, "results", name))


def fake_inject_summary(fix):
    """The review's exact false-pass: baseline copied as the inject archive with
    only summary.inject_fail flipped to true."""
    base = json.load(open(os.path.join(fix, "results", "accuracy_matrix_baseline.json")))
    base["summary"]["inject_fail"] = True
    with open(os.path.join(fix, "results", "accuracy_matrix_inject.json"), "w") as f:
        json.dump(base, f, indent=1)


def nan_samples(fix):
    path = os.path.join(fix, "results", "perf_native_r3.json")
    d = json.load(open(path))
    n = len(d["results"]["cast_to/float32"]["samples_ms"])
    d["results"]["cast_to/float32"]["samples_ms"] = [float("nan")] * n
    with open(path, "w") as f:
        json.dump(d, f, indent=1)


def empty_rank(fix):
    with open(os.path.join(fix, "results", "probe8_fsdp2_native.rank1.json"), "w") as f:
        json.dump({}, f)


def truncate_samples(fix):
    path = os.path.join(fix, "results", "perf_gems_full_baseline_r1.json")
    d = json.load(open(path))
    d["results"]["gelu_fwd_none/float32"]["samples_ms"] = d["results"]["gelu_fwd_none/float32"]["samples_ms"][:29]
    with open(path, "w") as f:
        json.dump(d, f, indent=1)


cases = []
tmp = tempfile.mkdtemp(prefix="check_run_neg_")
try:
    # 0. pristine fixture passes
    fix = make_fixture(tmp)
    rc, out = run_check(fix)
    cases.append(("pristine archive passes check_run", rc == 0, out[-300:]))

    # 1. phase abnormal exit (rc 23 vs expected 0)
    shutil.rmtree(fix)
    fix = make_fixture(tmp)
    mutate_phase_rc(fix)
    rc, out = run_check(fix)
    cases.append(("phase rc=23 vs expected 0 -> failure naming the phase",
                  rc != 0 and "perf_native_r1" in out, out[-400:]))

    # 2. missing performance rep (2-process table)
    shutil.rmtree(fix)
    fix = make_fixture(tmp)
    remove_rep(fix)
    rc, out = run_check(fix)
    cases.append(("missing perf rep -> failure naming the rep",
                  rc != 0 and "perf_native_r3" in out, out[-400:]))

    # 3. truncated samples (<30)
    shutil.rmtree(fix)
    fix = make_fixture(tmp)
    truncate_samples(fix)
    rc, out = run_check(fix)
    cases.append(("29 samples -> failure with sample-count message",
                  rc != 0 and "samples, need 30" in out, out[-400:]))

    # 4. build_report MUST refuse a missing performance rep (the review's exact
    #    reproduction: previously a 2-process archive still produced a formal table)
    build = os.path.join(HERE, "build_report.py")

    def clear_generated_tables(fix):
        for name in ("report_tables.md", "report_summary.json"):
            path = os.path.join(fix, "results", name)
            if os.path.exists(path):
                os.unlink(path)

    shutil.rmtree(fix)
    fix = make_fixture(tmp)
    clear_generated_tables(fix)
    p = subprocess.run([sys.executable, build], cwd=fix, capture_output=True, text=True, timeout=300)
    tables = os.path.join(fix, "results", "report_tables.md")
    cases.append(("build_report on pristine archive produces tables",
                  p.returncode == 0 and os.path.exists(tables), (p.stdout + p.stderr)[-300:]))

    shutil.rmtree(fix)
    fix = make_fixture(tmp)
    clear_generated_tables(fix)
    remove_rep(fix)
    p = subprocess.run([sys.executable, build], cwd=fix, capture_output=True, text=True, timeout=300)
    cases.append(("build_report missing perf rep -> exit 2 and NO tables",
                  p.returncode == 2 and not os.path.exists(os.path.join(fix, "results", "report_tables.md")),
                  (p.stdout + p.stderr)[-300:]))

    # 6-9. review round 3: three archive-forgery false-pass cases + build_report NaN
    shutil.rmtree(fix)
    fix = make_fixture(tmp)
    fake_inject_summary(fix)
    rc, out = run_check(fix)
    cases.append(("fake inject (flag flip only) -> rejected, names accuracy inject",
                  rc != 0 and "accuracy inject" in out, out[-400:]))

    shutil.rmtree(fix)
    fix = make_fixture(tmp)
    nan_samples(fix)
    rc, out = run_check(fix)
    cases.append(("NaN samples -> rejected, names cast_to/float32",
                  rc != 0 and "non-finite or non-positive samples" in out and "cast_to/float32" in out, out[-400:]))

    shutil.rmtree(fix)
    fix = make_fixture(tmp)
    empty_rank(fix)
    rc, out = run_check(fix)
    cases.append(("empty rank1 record -> rejected, names rank1",
                  rc != 0 and "rank1" in out and "EMPTY" in out, out[-400:]))

    shutil.rmtree(fix)
    fix = make_fixture(tmp)
    clear_generated_tables(fix)
    nan_samples(fix)
    p = subprocess.run([sys.executable, build], cwd=fix, capture_output=True, text=True, timeout=300)
    cases.append(("build_report NaN samples -> exit 2 and NO tables",
                  p.returncode == 2 and not os.path.exists(os.path.join(fix, "results", "report_tables.md")),
                  (p.stdout + p.stderr)[-300:]))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

fails = 0
for name, ok, tail in cases:
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        print("----- check_run output tail -----")
        print(tail)
        fails += 1
print(f"\n{fails} failure(s)")
sys.exit(0 if fails == 0 else 1)

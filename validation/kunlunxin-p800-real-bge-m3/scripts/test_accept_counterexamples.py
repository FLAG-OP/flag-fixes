#!/usr/bin/env python3
"""Counterexamples against the ARCHIVED acceptance evidence (CPU only).

Copies results/numerics-2026-12-02 to a temporary directory, mutates one file at a time, and runs
the real numerics_accept.py entry.  This is the archived counterpart of the synthetic selftest: it
shows that an empty/partial final-state record is PENDING, a wrong final-state digest or a NaN is
FAIL, and a NaN replay summary is FAIL -- none of them can pass.

    python3 test_accept_counterexamples.py --batch results/numerics-2026-12-02
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def run_accept(work: str) -> tuple[int, dict]:
    verdict = os.path.join(work, "verdict.json")
    proc = subprocess.run([sys.executable, os.path.join(HERE, "numerics_accept.py"),
                           "--manifest", os.path.join(work, "acceptance_manifest.json"),
                           "--out", verdict], capture_output=True, text=True)
    return proc.returncode, json.load(open(verdict))


def check(name: str, check_id: str, want: str) -> bool:
    ok = check_id == want
    print(f"  {'ok  ' if ok else 'FAIL'} {name:<62} {check_id}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", default="results/numerics-2026-12-02")
    a = ap.parse_args()
    src = os.path.abspath(a.batch)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "batch")
        shutil.copytree(src, work)
        fc_path = os.path.join(work, "trajectory", "final_compare.json")
        rp_path = os.path.join(work, "replay", "replay.json")
        fc0 = json.load(open(fc_path))
        rp0 = json.load(open(rp_path))

        def verdict_of(checks: dict, ident: str) -> str:
            return next(c["verdict"] for c in checks["checks"] if c["id"] == ident)

        rc, v = run_accept(work)
        ok &= check(f"baseline archived verdict (overall {v['overall']}, exit {v['exit']})", v["overall"], "FAIL")
        ok &= check("baseline trajectory check", verdict_of(v, "trajectory"), "PASS")
        ok &= check("baseline replay check", verdict_of(v, "replay"), "PASS")

        fc = copy.deepcopy(fc0); fc["configs"] = {}
        json.dump(fc, open(fc_path, "w"), indent=1)
        rc, v = run_accept(work)
        ok &= check("empty final-state configuration map", verdict_of(v, "trajectory"), "PENDING")

        fc = copy.deepcopy(fc0); fc["configs"].pop("gemm")
        json.dump(fc, open(fc_path, "w"), indent=1)
        rc, v = run_accept(work)
        ok &= check("one candidate final state missing (gemm)", verdict_of(v, "trajectory"), "PENDING")

        fc = copy.deepcopy(fc0); fc["configs"]["gemm"]["param_sha16"] = "deadbeef"
        fc["configs"]["gemm"]["matches_summary"] = True
        json.dump(fc, open(fc_path, "w"), indent=1)
        rc, v = run_accept(work)
        ok &= check("wrong gemm final-state digest, matches_summary=true", verdict_of(v, "trajectory"), "FAIL")

        fc = copy.deepcopy(fc0); fc["configs"]["gemm"]["param_l2_rel_max"] = float("nan")
        json.dump(fc, open(fc_path, "w"), indent=1)
        rc, v = run_accept(work)
        ok &= check("NaN final-state error (gemm)", verdict_of(v, "trajectory"), "FAIL")

        json.dump(fc0, open(fc_path, "w"), indent=1)
        rp = copy.deepcopy(rp0); rp["cases"]["real_sequence"][0]["summary"]["fused_vs_R2"]["l2_rel_max"] = float("nan")
        json.dump(rp, open(rp_path, "w"), indent=1)
        rc, v = run_accept(work)
        ok &= check("NaN fused_vs_R2 l2_rel_max in replay summary", verdict_of(v, "replay"), "FAIL")

    print("archived counterexamples", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

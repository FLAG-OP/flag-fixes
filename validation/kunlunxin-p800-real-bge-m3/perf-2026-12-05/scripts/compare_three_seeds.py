#!/usr/bin/env python3
"""Run trajectory_candidate_compare.py for seeds 42/43/44 and aggregate.

The candidate and native final states live in different directories; this
script stages symlinks in a unique temporary directory (no hardcoded /tmp
path), writes each seed's compare JSON next to --out as a persistent file, and
propagates comparator failures to the aggregate exit code.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE = os.path.join(HERE, "trajectory_candidate_compare.py")
CRITERIA = os.path.join(HERE, "criteria_trajectory_v1.json")


def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-fused", choices=["auto", "true", "false"], default="auto")
    ap.add_argument("--seed42-candidate", required=True)
    ap.add_argument("--seed42-native", required=True)
    ap.add_argument("--seed43-candidate", required=True)
    ap.add_argument("--seed43-native", required=True)
    ap.add_argument("--seed44-candidate", required=True)
    ap.add_argument("--seed44-native", required=True)
    a = ap.parse_args()

    pairs = {
        42: (a.seed42_candidate, a.seed42_native),
        43: (a.seed43_candidate, a.seed43_native),
        44: (a.seed44_candidate, a.seed44_native),
    }
    out_path = os.path.abspath(a.out)
    out_dir = os.path.dirname(out_path) or "."
    out_stem = os.path.splitext(os.path.basename(out_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", a.label)[:60] or "compare"
    out = {"label": a.label, "seeds": {}, "overall": "PASS"}
    for seed, (cand, ref) in pairs.items():
        result_path = os.path.join(out_dir, f"{out_stem}.seed{seed}.compare.json")
        with tempfile.TemporaryDirectory(prefix=f"trajectory-{safe_label}-s{seed}-") as stage:
            os.makedirs(os.path.join(stage, "candidate"))
            os.makedirs(os.path.join(stage, "native"))
            link(os.path.join(cand, "summary.json"), os.path.join(stage, "candidate", "summary.json"))
            link(os.path.join(cand, "final.pt"), os.path.join(stage, "candidate", "final.pt"))
            link(os.path.join(ref, "summary.json"), os.path.join(stage, "native", "summary.json"))
            link(os.path.join(ref, "final.pt"), os.path.join(stage, "native", "final.pt"))
            cmd = [sys.executable, COMPARE, "--trajectory", stage, "--reference", "native",
                   "--candidate", "candidate", "--criteria", CRITERIA,
                   "--expect-fused", a.expect_fused, "--out", result_path]
            proc = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL)
        if not os.path.exists(result_path):
            out["seeds"][str(seed)] = {
                "verdict": "FAIL", "comparator_returncode": proc.returncode,
                "failures": [f"comparator did not produce {result_path}"], "compare": result_path,
            }
            out["overall"] = "FAIL"
            print(f"seed {seed}: FAIL comparator rc={proc.returncode} produced no result", flush=True)
            continue
        d = json.load(open(result_path))
        failures = list(d.get("failures") or [])
        if proc.returncode != 0:
            failures.append(f"comparator exited {proc.returncode}")
        verdict = "PASS" if (d.get("verdict") == "PASS" and proc.returncode == 0 and not failures) else "FAIL"
        out["seeds"][str(seed)] = {
            "verdict": verdict,
            "comparator_returncode": proc.returncode,
            "loss_max_rel": d.get("loss", {}).get("max_rel"),
            "first_over": d.get("loss", {}).get("first_over"),
            "final_param_l2_rel_max": d.get("final", {}).get("param_l2_rel_max"),
            "final_param_max_abs": d.get("final", {}).get("param_max_abs"),
            "worst_tensor": d.get("final", {}).get("worst_tensor"),
            "expected_checks": d.get("expected_checks"),
            "failures": failures,
            "diagnostics": d.get("diagnostics"),
            "compare": result_path,
        }
        if verdict != "PASS":
            out["overall"] = "FAIL"
        print(f"seed {seed}: {verdict} rc={proc.returncode} "
              f"loss_max={out['seeds'][str(seed)]['loss_max_rel']} "
              f"param_l2={out['seeds'][str(seed)]['final_param_l2_rel_max']} "
              f"max_abs={out['seeds'][str(seed)]['final_param_max_abs']}", flush=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print("saved", out_path, "overall", out["overall"])
    return 0 if out["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

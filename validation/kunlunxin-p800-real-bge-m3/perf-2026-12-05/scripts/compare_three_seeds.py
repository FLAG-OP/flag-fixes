#!/usr/bin/env python3
"""Run trajectory_candidate_compare.py for seeds 42/43/44 and aggregate.

The candidate and native final states live in different directories; this
script stages symlinks under /tmp/opencode and calls the single-pair comparator.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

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
    out = {"label": a.label, "seeds": {}, "overall": "PASS"}
    for seed, (cand, ref) in pairs.items():
        stage = os.path.join("/tmp/opencode", f"three-seed-{a.label}-s{seed}")
        shutil.rmtree(stage, ignore_errors=True)
        os.makedirs(os.path.join(stage, "candidate"))
        os.makedirs(os.path.join(stage, "native"))
        link(os.path.join(cand, "summary.json"), os.path.join(stage, "candidate", "summary.json"))
        link(os.path.join(cand, "final.pt"), os.path.join(stage, "candidate", "final.pt"))
        link(os.path.join(ref, "summary.json"), os.path.join(stage, "native", "summary.json"))
        link(os.path.join(ref, "final.pt"), os.path.join(stage, "native", "final.pt"))
        result_path = os.path.join(stage, "compare.json")
        cmd = [sys.executable, COMPARE, "--trajectory", stage, "--reference", "native",
               "--candidate", "candidate", "--criteria", CRITERIA,
               "--expect-fused", a.expect_fused, "--out", result_path]
        subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL)
        if not os.path.exists(result_path):
            raise SystemExit(f"comparator did not produce {result_path}")
        d = json.load(open(result_path))
        out["seeds"][str(seed)] = {
            "verdict": d["verdict"],
            "loss_max_rel": d["loss"]["max_rel"],
            "first_over": d["loss"]["first_over"],
            "final_param_l2_rel_max": d["final"]["param_l2_rel_max"],
            "final_param_max_abs": d["final"]["param_max_abs"],
            "worst_tensor": d["final"]["worst_tensor"],
            "failures": d["failures"],
            "compare": result_path,
        }
        if d["verdict"] != "PASS":
            out["overall"] = "FAIL"
        print(f"seed {seed}: {d['verdict']} loss_max={d['loss']['max_rel']:.6f} "
              f"param_l2={d['final']['param_l2_rel_max']:.6f} max_abs={d['final']['param_max_abs']:.6g}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out, "overall", out["overall"])
    return 0 if out["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

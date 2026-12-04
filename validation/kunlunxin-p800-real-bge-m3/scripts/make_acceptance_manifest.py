#!/usr/bin/env python3
"""Build the issue #9 acceptance manifest from the batch artefacts and run the verdict entry.

The manifest is data only: it names the frozen criteria files and the evidence of every check.
numerics_accept.py turns it into PASS / FAIL / PENDING / BLOCKED with a non-zero exit unless the
overall verdict is PASS.  Missing evidence stays PENDING; it is never filled in by hand.

    python3 make_acceptance_manifest.py --batch results-clean/numerics-2026-12-02 \
        --out acceptance_manifest.json --verdict acceptance_verdict.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

CONFIGS = ("gemm", "opt", "gelu", "all", "gelu_gemm")
TRAJECTORY = ("native", "native_r2", "gemm", "opt", "gelu", "all", "gelu_gemm")
# Declared completeness set for the fixed-weight comparison: the seven selected micro-batches
# and the fourteen frozen rules emitted by numerics_compare_fixed.py for this batch.  A compact
# evidence file that lost a batch or a rule must not pass just because the rest is clean.
FIXED_BATCHES = (0, 1, 2, 3, 5, 23, 56)
FIXED_RULES = ("nonfinite", "loss_rel", "logits_l2_rel", "anchors_l2_rel", "positives_l2_rel",
               "negatives0_l2_rel", "negatives1_l2_rel", "negatives2_l2_rel",
               "grad_pre_tensor_l2_rel_max", "grad_pre_small_abs_norm_max", "grad_pre_flattened_cosine",
               "grad_post_tensor_l2_rel_max", "grad_post_small_abs_norm_max", "grad_post_flattened_cosine")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", default="results-clean/numerics-2026-12-02")
    ap.add_argument("--out", default="acceptance_manifest.json")
    ap.add_argument("--verdict", default="acceptance_verdict.json")
    a = ap.parse_args()
    base = os.path.abspath(a.batch)
    rel = lambda p: os.path.relpath(p, os.path.dirname(os.path.abspath(a.out)))  # noqa: E731

    fixed = {cfg: rel(os.path.join(base, "compare", f"native_vs_{cfg}.json")) for cfg in CONFIGS}
    runs = {cfg: rel(os.path.join(base, "trajectory", cfg, "summary.json")) for cfg in TRAJECTORY
            if os.path.exists(os.path.join(base, "trajectory", cfg, "summary.json"))}
    finals = {cfg: rel(os.path.join(base, "trajectory", cfg, "final.pt")) for cfg in TRAJECTORY
              if os.path.exists(os.path.join(base, "trajectory", cfg, "final.pt"))}
    fc = os.path.join(base, "trajectory", "final_compare.json")
    manifest = {
        "name": "issue9-2026-12-02 fixed-step + optimizer replay + 6-step trajectory",
        "criteria_signoff": "pending",
        "checks": [
            {"id": "fixed", "kind": "fixed", "criteria": "criteria_fixed_v1.json",
             "expected_batches": list(FIXED_BATCHES), "expected_rules": list(FIXED_RULES),
             "evidence": fixed},
            {"id": "replay", "kind": "replay", "criteria": "criteria_replay_v1.json",
             "evidence": {"replay": rel(os.path.join(base, "replay", "replay.json"))}},
            {"id": "trajectory", "kind": "trajectory", "criteria": "criteria_trajectory_v1.json",
             "evidence": {"runs": runs, "final": finals,
                          **({"final_compare": rel(fc)} if os.path.exists(fc) else {})}},
        ],
    }
    json.dump(manifest, open(a.out, "w"), indent=1)
    print(f"manifest {a.out}")
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics_accept.py"),
           "--manifest", a.out, "--out", a.verdict]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())

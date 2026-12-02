#!/usr/bin/env python3
"""Compare the saved final parameters of a trajectory matrix against native, compactly.

The trajectory runner can save the full final state (params + grads + optimizer state) per
configuration; each file is several GiB, so it cannot be committed.  This script reads those
files once, verifies that each one still matches the per-step digest recorded in its
summary.json (so the compact record is bound to the trajectory that was actually run), and
writes the per-tensor worst values the acceptance rules need.  numerics_accept.py consumes the
result when the full files are not present.

    python3 trajectory_final_compare.py --trajectory results-clean/numerics-2026-12-02/trajectory \
        --out results-clean/numerics-2026-12-02/trajectory/final_compare.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import torch


def digest(t: torch.Tensor | None) -> str:
    if t is None:
        return "none"
    h = hashlib.sha256()
    h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def param_digest(params: list[torch.Tensor]) -> str:
    return hashlib.sha256(b"".join(bytes.fromhex(digest(p)) for p in params)).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectory", default="results-clean/numerics-2026-12-02/trajectory")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out_path = a.out or os.path.join(a.trajectory, "final_compare.json")

    cfgs = [c for c in ("native", "native_r2", "gemm", "opt", "gelu", "all", "gelu_gemm")
            if os.path.exists(os.path.join(a.trajectory, c, "final.pt"))]
    if "native" not in cfgs:
        print("FAILED: no native final.pt", file=sys.stderr)
        return 2
    summaries = {}
    for cfg in cfgs:
        summaries[cfg] = json.load(open(os.path.join(a.trajectory, cfg, "summary.json")))

    ref = torch.load(os.path.join(a.trajectory, "native", "final.pt"), map_location="cpu", weights_only=False, mmap=True)
    ref_names, ref_params = ref["names"], ref["params"]
    ref_digest = param_digest(ref_params)
    ref_summary_digest = summaries["native"]["steps_record"][-1]["param_sha_16"]
    result = {
        "reference": "native",
        "params": len(ref_params),
        "names_sha16": hashlib.sha256("\n".join(ref_names).encode()).hexdigest()[:16],
        "native_param_sha16": ref_digest,
        "native_matches_summary": ref_digest == ref_summary_digest,
        "configs": {},
    }
    if not result["native_matches_summary"]:
        print(f"FAILED: native final.pt digest {ref_digest} != summary {ref_summary_digest}", file=sys.stderr)
        return 1

    for cfg in cfgs:
        if cfg == "native":
            continue
        st = torch.load(os.path.join(a.trajectory, cfg, "final.pt"), map_location="cpu", weights_only=False, mmap=True)
        entry = {"names_equal": st["names"] == ref_names,
                 "param_sha16": param_digest(st["params"]),
                 "matches_summary": None, "param_l2_rel_max": None, "worst_tensor": None, "param_max_abs": None}
        entry["matches_summary"] = entry["param_sha16"] == summaries[cfg]["steps_record"][-1]["param_sha_16"]
        worst_rel, worst_name, worst_abs = 0.0, None, 0.0
        for name, x, y in zip(ref_names, st["params"], ref_params):
            x64 = x.detach().to(torch.float64).flatten()
            y64 = y.detach().to(torch.float64).flatten()
            d = x64 - y64
            ny = float(y64.norm())
            if ny > 0:
                rel = float(d.norm()) / ny
                if rel > worst_rel:
                    worst_rel, worst_name = rel, name
            worst_abs = max(worst_abs, float(d.abs().max()) if d.numel() else 0.0)
        entry["param_l2_rel_max"], entry["worst_tensor"], entry["param_max_abs"] = worst_rel, worst_name, worst_abs
        result["configs"][cfg] = entry
        print(f"{cfg}: names_equal {entry['names_equal']} digest_matches_summary {entry['matches_summary']} "
              f"l2_rel_max {worst_rel:.6f} ({worst_name}) max_abs {worst_abs:.6f}", flush=True)
        del st
    json.dump(result, open(out_path, "w"), indent=1)
    print(f"saved {out_path}", flush=True)
    ok = all(v["names_equal"] and v["matches_summary"] for v in result["configs"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

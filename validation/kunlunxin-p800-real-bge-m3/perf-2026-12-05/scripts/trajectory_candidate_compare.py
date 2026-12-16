#!/usr/bin/env python3
"""Strict 300-step trajectory check for one candidate vs a same-tree native run.

Uses criteria_trajectory_v1.json thresholds.  The candidate and reference must
share input fingerprint, initial parameter digest, step count and names; final
parameters are compared per tensor (l2 rel max, max abs) and bound to each
summary's last-step parameter digest.

    python3 trajectory_candidate_compare.py \
      --trajectory results-clean/numerics-2026-12-10-300step-current-s42 \
      --reference native_current --candidate gelu_bwd_only \
      --criteria criteria_trajectory_v1.json --out final_compare_candidate.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import torch


def digest(t):
    h = hashlib.sha256()
    h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def param_digest(params):
    return hashlib.sha256(b"".join(bytes.fromhex(digest(p)) for p in params)).hexdigest()[:16]


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def is_count_zero(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) == 0


def tensor_nonfinite_count(t):
    if not torch.is_tensor(t):
        return 0
    return int((~torch.isfinite(t)).sum().item())


def load_summary(traj, label):
    path = os.path.join(traj, label, "summary.json")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    return json.load(open(path)), path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--reference", default="native_current")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--criteria", default="criteria_trajectory_v1.json")
    ap.add_argument("--expect-fused", choices=["auto", "true", "false"], default="auto",
                    help="optimizer fused expectation; auto records the value without failing")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    criteria = json.load(open(a.criteria))["rules"]
    loss_limit = float(criteria["loss_rel_max_per_step"]["max"])
    rel_limit = float(criteria["param_l2_rel_max_per_tensor"]["max"])
    abs_limit = float(criteria["param_max_abs"]["max"])

    ref, ref_path = load_summary(a.trajectory, a.reference)
    cand, cand_path = load_summary(a.trajectory, a.candidate)
    failures, notes = [], []

    # Alignment and noise-floor rules that can be checked for this pair.
    for key, label in (("input_fingerprint_all_consumed_sha16", "consumed input stream"),
                       ("initial_param_sha16", "initial parameters"),
                       ("steps", "step count"),
                       ("seed", "seed"),
                       ("batch_rows", "batch_rows"),
                       ("accum", "gradient accumulation")):
        if ref.get(key) != cand.get(key):
            failures.append(f"{label} differs: {cand.get(key)!r} vs {ref.get(key)!r}")
    for label, d in (("reference", ref), ("candidate", cand)):
        recs = d.get("steps_record")
        if not isinstance(recs, list) or len(recs) != d.get("steps"):
            failures.append(f"{label} steps_record length differs from steps")
        else:
            ids = [r.get("step") for r in recs]
            if ids != list(range(len(recs))):
                failures.append(f"{label} steps_record is missing/duplicate steps")
        if not is_count_zero(d.get("failures")):
            failures.append(f"{label} failures missing/untested or nonzero: {d.get('failures')!r}")
    if len(ref.get("steps_record", [])) != len(cand.get("steps_record", [])):
        failures.append("steps_record length differs")
    if not (isinstance(cand.get("diagnostics_enabled"), bool) and cand.get("diagnostics_enabled")):
        failures.append("candidate diagnostics_enabled missing/false (diagnostics untested or disabled)")
    if cand.get("first_anomaly") not in (None,):
        failures.append(f"candidate recorded first_anomaly: {cand.get('first_anomaly')}")
    cand_fused = (cand.get("optimizer_impl") or {}).get("fused")
    if a.expect_fused == "false" and cand_fused is not False:
        failures.append(f"candidate optimizer fused={cand_fused}, expected False")
    if a.expect_fused == "true" and cand_fused is not True:
        failures.append(f"candidate optimizer fused={cand_fused}, expected True")

    rel = []
    first_over = None
    step_diag = []
    for t, r in zip(cand["steps_record"], ref["steps_record"]):
        for label, rec in (("reference", r), ("candidate", t)):
            for key in ("grad_nonfinite", "params_nonfinite", "optimizer_state_nonfinite"):
                val = rec.get(key)
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                    failures.append(f"{label} step {rec.get('step')} {key} missing/untested: {val!r}")
                elif float(val) != 0.0:
                    failures.append(f"{label} step {rec.get('step')} {key}={val!r} > 0")
            if rec.get("loss_nonfinite") is not None and not is_count_zero(rec.get("loss_nonfinite")):
                failures.append(f"{label} step {rec.get('step')} loss_nonfinite={rec.get('loss_nonfinite')!r}")
            if label == "candidate":
                diag = rec.get("diagnostics")
                if not isinstance(diag, dict) or not all(
                    diag.get(k) is True for k in ("loss", "gradients", "params", "optimizer_state")
                ):
                    failures.append(f"candidate step {rec.get('step')} diagnostics missing/untested: {diag!r}")
                if rec.get("first_anomaly") is not None:
                    failures.append(f"candidate step {rec.get('step')} first_anomaly: {rec.get('first_anomaly')!r}")
        step_diag.append({
            "step": t.get("step"),
            "grad_nonfinite": t.get("grad_nonfinite"),
            "params_nonfinite": t.get("params_nonfinite"),
            "optimizer_state_nonfinite": t.get("optimizer_state_nonfinite"),
        })
        if not finite(t.get("step_loss_mean")) or not finite(r.get("step_loss_mean")):
            failures.append("non-finite step loss")
            break
        v = abs(t["step_loss_mean"] - r["step_loss_mean"]) / max(abs(r["step_loss_mean"]), 1e-12)
        rel.append(v)
        if first_over is None and v > loss_limit:
            first_over = {"step": t.get("step"), "native_loss": r.get("step_loss_mean"),
                          "candidate_loss": t.get("step_loss_mean"), "rel": v}
    loss_max = max(rel, default=0.0)
    if loss_max > loss_limit:
        failures.append(f"per-step loss rel max {loss_max:.6f} above {loss_limit}")
    else:
        notes.append(f"per-step loss rel max {loss_max:.6f} <= {loss_limit}")

    # Final state comparison.
    ref_final = os.path.join(a.trajectory, a.reference, "final.pt")
    cand_final = os.path.join(a.trajectory, a.candidate, "final.pt")
    for p in (ref_final, cand_final):
        if not os.path.exists(p):
            raise SystemExit(f"missing final state {p}")
    R = torch.load(ref_final, map_location="cpu", weights_only=False, mmap=True)
    C = torch.load(cand_final, map_location="cpu", weights_only=False, mmap=True)
    ref_digest, cand_digest = param_digest(R["params"]), param_digest(C["params"])
    ref_last = (ref.get("steps_record") or [{}])[-1].get("param_sha_16")
    cand_last = (cand.get("steps_record") or [{}])[-1].get("param_sha_16")
    if ref_digest != ref_last:
        failures.append(f"reference final.pt digest {ref_digest} != summary {ref_last}")
    if cand_digest != cand_last:
        failures.append(f"candidate final.pt digest {cand_digest} != summary {cand_last}")
    if C["names"] != R["names"]:
        failures.append("final parameter names/order differ from reference")

    # Validate saved final gradients and optimizer state (expected no-grad set included).
    final_grads_info = {"reference_present": False, "candidate_present": False, "checked": 0, "nonfinite": 0, "presence_mismatch": 0}
    final_state_info = {"reference_present": False, "candidate_present": False, "tensors_checked": 0, "nonfinite": 0, "key_mismatch": 0}
    ref_grads = R.get("grads")
    cand_grads = C.get("grads")
    final_grads_info["reference_present"] = isinstance(ref_grads, list)
    final_grads_info["candidate_present"] = isinstance(cand_grads, list)
    if not final_grads_info["candidate_present"]:
        failures.append("candidate final checkpoint grads missing/untested")
    elif not final_grads_info["reference_present"]:
        failures.append("reference final checkpoint grads missing")
    else:
        if len(cand_grads) != len(C["names"]) or len(ref_grads) != len(R["names"]):
            failures.append("final grads length differs from parameter names")
        for name, gc, gr in zip(C["names"], cand_grads, ref_grads):
            if gc is None or gr is None:
                if (gc is None) != (gr is None):
                    final_grads_info["presence_mismatch"] += 1
                    failures.append(f"final grad participation mismatch for {name}: cand_none={gc is None} ref_none={gr is None}")
                continue
            final_grads_info["checked"] += 1
            nf = tensor_nonfinite_count(gc)
            if nf:
                final_grads_info["nonfinite"] += nf
                failures.append(f"candidate final grad non-finite in {name}: {nf} elements")

    ref_os = R.get("optimizer_state")
    cand_os = C.get("optimizer_state")
    final_state_info["reference_present"] = isinstance(ref_os, dict)
    final_state_info["candidate_present"] = isinstance(cand_os, dict)
    if not final_state_info["candidate_present"]:
        failures.append("candidate final optimizer_state missing/untested")
    elif not final_state_info["reference_present"]:
        failures.append("reference final optimizer_state missing")
    else:
        if set(cand_os.keys()) != set(ref_os.keys()):
            final_state_info["key_mismatch"] += 1
            failures.append("candidate final optimizer_state parameter-name set differs from reference")
        for name in sorted(set(cand_os.keys()) | set(ref_os.keys())):
            cs = cand_os.get(name)
            rs = ref_os.get(name)
            if not isinstance(cs, dict) or not isinstance(rs, dict):
                final_state_info["key_mismatch"] += 1
                failures.append(f"candidate final optimizer_state entry missing/not dict for {name}")
                continue
            if set(cs.keys()) != set(rs.keys()):
                final_state_info["key_mismatch"] += 1
                failures.append(f"candidate final optimizer_state keys differ for {name}: {sorted(cs.keys())} vs {sorted(rs.keys())}")
            for key, value in cs.items():
                if torch.is_tensor(value):
                    final_state_info["tensors_checked"] += 1
                    nf = tensor_nonfinite_count(value)
                    if nf:
                        final_state_info["nonfinite"] += nf
                        failures.append(f"candidate final optimizer_state non-finite in {name}.{key}: {nf} elements")
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    if not math.isfinite(float(value)):
                        final_state_info["nonfinite"] += 1
                        failures.append(f"candidate final optimizer_state non-finite scalar in {name}.{key}")

    worst_rel, worst_name, worst_abs, worst_abs_name = 0.0, None, 0.0, None
    nonfinite = 0
    for name, x, y in zip(R["names"], C["params"], R["params"]):
        x64 = x.detach().to(torch.float64).flatten()
        y64 = y.detach().to(torch.float64).flatten()
        if not bool(torch.isfinite(x64).all()) or not bool(torch.isfinite(y64).all()):
            nonfinite += 1
            continue
        d = x64 - y64
        ny = float(y64.norm())
        if ny > 0:
            v = float(d.norm()) / ny
            if v > worst_rel:
                worst_rel, worst_name = v, name
        va = float(d.abs().max()) if d.numel() else 0.0
        if va > worst_abs:
            worst_abs, worst_abs_name = va, name
    if nonfinite:
        failures.append(f"{nonfinite} non-finite final parameter tensors")
    if worst_rel > rel_limit:
        failures.append(f"final param l2_rel max {worst_rel:.6f} ({worst_name}) above {rel_limit}")
    if worst_abs > abs_limit:
        failures.append(f"final param max_abs {worst_abs:.6f} ({worst_abs_name}) above {abs_limit}")

    result = {
        "criteria": criteria.get("version", "trajectory-v1"),
        "reference": a.reference, "candidate": a.candidate,
        "reference_summary": ref_path, "candidate_summary": cand_path,
        "input_fingerprint": ref.get("input_fingerprint_all_consumed_sha16"),
        "consumed_micro_batches": ref.get("consumed_micro_batches_count"),
        "steps": ref.get("steps"),
        "candidate_optimizer": cand.get("optimizer_impl"),
        "loss": {"max_rel": loss_max, "first_over": first_over,
                 "step0_ref": ref["steps_record"][0]["step_loss_mean"],
                 "step0_cand": cand["steps_record"][0]["step_loss_mean"]},
        "final": {"params": len(R["params"]), "names_equal": C["names"] == R["names"],
                  "reference_param_sha16": ref_digest,
                  "candidate_param_sha16": cand_digest,
                  "reference_matches_summary": ref_digest == ref_last,
                  "candidate_matches_summary": cand_digest == cand_last,
                  "param_l2_rel_max": worst_rel, "worst_tensor": worst_name,
                  "param_max_abs": worst_abs, "max_abs_tensor": worst_abs_name},
        "diagnostics": {
            "candidate_diagnostics_enabled": cand.get("diagnostics_enabled"),
            "per_step_nonfinite": step_diag,
            "final_grads": final_grads_info,
            "final_optimizer_state": final_state_info,
        },
        "thresholds": {"loss_rel_max_per_step": loss_limit,
                       "param_l2_rel_max_per_tensor": rel_limit,
                       "param_max_abs": abs_limit},
        "notes": notes, "failures": failures,
        "verdict": "PASS" if not failures else "FAIL",
    }
    json.dump(result, open(a.out, "w"), indent=1)
    print(json.dumps(result, indent=1)[:6000])
    print("saved", a.out, "verdict", result["verdict"])
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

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


def is_uint(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def tensor_nonfinite_count(t):
    if not torch.is_tensor(t):
        return 0
    return int((~torch.isfinite(t)).sum().item())


def tensor_leaf_count(obj):
    """Count Tensor leaves in a nested dict/list payload (no hardcoded BGE sizes)."""
    if torch.is_tensor(obj):
        return 1
    if isinstance(obj, dict):
        return sum(tensor_leaf_count(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_leaf_count(v) for v in obj)
    return 0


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

    # Load final checkpoints before per-step count validation: expected check
    # counts come from the actual parameter/no-grad/optimizer-state sets.
    ref_final = os.path.join(a.trajectory, a.reference, "final.pt")
    cand_final = os.path.join(a.trajectory, a.candidate, "final.pt")
    for p in (ref_final, cand_final):
        if not os.path.exists(p):
            raise SystemExit(f"missing final state {p}")
    R = torch.load(ref_final, map_location="cpu", weights_only=False, mmap=True)
    C = torch.load(cand_final, map_location="cpu", weights_only=False, mmap=True)
    names_R = R.get("names")
    names_C = C.get("names")
    names = list(names_C) if isinstance(names_C, list) else []
    if not isinstance(names_R, list) or not isinstance(names_C, list):
        failures.append("final parameter names missing/not a list")
    elif names_C != names_R:
        failures.append("final parameter names/order differ from reference")

    ref_params = R.get("params")
    cand_params = C.get("params")
    if not isinstance(ref_params, list) or not isinstance(cand_params, list):
        failures.append("final parameter tensor list missing/not a list")
        ref_params, cand_params = [], []
    else:
        if len(ref_params) != len(names_R or []) or len(cand_params) != len(names_C or []):
            failures.append("final parameter tensor count differs from names")
    try:
        ref_digest, cand_digest = param_digest(ref_params), param_digest(cand_params)
    except Exception:
        ref_digest = cand_digest = None
    ref_last = (ref.get("steps_record") or [{}])[-1].get("param_sha_16")
    cand_last = (cand.get("steps_record") or [{}])[-1].get("param_sha_16")
    if ref_digest != ref_last:
        failures.append(f"reference final.pt digest {ref_digest} != summary {ref_last}")
    if cand_digest != cand_last:
        failures.append(f"candidate final.pt digest {cand_digest} != summary {cand_last}")

    # Declared no-grad parameters (e.g. unused pooler) are the only entries
    # allowed to have None gradients.  Arbitrary missing gradients are rejected.
    declared_raw = cand.get("expected_no_grad_params")
    if not isinstance(declared_raw, list) or not all(isinstance(x, str) for x in declared_raw):
        failures.append("candidate expected_no_grad_params missing/untested (declared no-grad names required)")
        declared_no_grad = set()
    else:
        if len(set(declared_raw)) != len(declared_raw):
            failures.append("candidate expected_no_grad_params contains duplicates")
        declared_no_grad = set(declared_raw)
        if isinstance(names_C, list):
            unknown = declared_no_grad - set(names_C)
            if unknown:
                failures.append(f"candidate expected_no_grad_params unknown parameter names: {sorted(unknown)}")

    # Validate saved final gradients for BOTH candidate and reference:
    # actual Tensor type, shape/dtype matching the owning parameter, finite,
    # and participation exactly matching the declared no-grad set.
    final_grads_info = {"reference_present": False, "candidate_present": False,
                        "checked": 0, "nonfinite": 0, "reference_nonfinite": 0,
                        "presence_mismatch": 0, "type_errors": 0, "shape_errors": 0}
    ref_grads = R.get("grads")
    cand_grads = C.get("grads")
    final_grads_info["reference_present"] = isinstance(ref_grads, list)
    final_grads_info["candidate_present"] = isinstance(cand_grads, list)
    if not final_grads_info["candidate_present"]:
        failures.append("candidate final checkpoint grads missing/untested")
    elif not final_grads_info["reference_present"]:
        failures.append("reference final checkpoint grads missing")
    elif not isinstance(names_C, list) or not isinstance(names_R, list):
        failures.append("final grads cannot be validated: parameter names missing")
    elif (len(cand_grads) != len(names_C) or len(ref_grads) != len(names_R)
          or len(cand_grads) != len(ref_grads)):
        failures.append("final grads length differs from parameter names")
    else:
        for i, name in enumerate(names_C):
            gc = cand_grads[i]
            gr = ref_grads[i]
            pc = cand_params[i] if i < len(cand_params) else None
            pr = ref_params[i] if i < len(ref_params) else None
            for side, val, param in (("candidate", gc, pc), ("reference", gr, pr)):
                if val is None:
                    continue
                if not torch.is_tensor(val):
                    final_grads_info["type_errors"] += 1
                    failures.append(
                        f"{side} final grad {name} has invalid type {type(val).__name__} "
                        "(expected Tensor or declared no-grad None)")
                    continue
                if torch.is_tensor(param):
                    if tuple(val.shape) != tuple(param.shape):
                        final_grads_info["shape_errors"] += 1
                        failures.append(
                            f"{side} final grad {name} shape {tuple(val.shape)} != param shape {tuple(param.shape)}")
                    if val.dtype != param.dtype:
                        final_grads_info["shape_errors"] += 1
                        failures.append(
                            f"{side} final grad {name} dtype {val.dtype} != param dtype {param.dtype}")
                nf = tensor_nonfinite_count(val)
                if nf:
                    if side == "candidate":
                        final_grads_info["nonfinite"] += nf
                    else:
                        final_grads_info["reference_nonfinite"] += nf
                    failures.append(f"{side} final grad non-finite in {name}: {nf} elements")

            if gc is None or gr is None:
                if (gc is None) != (gr is None):
                    final_grads_info["presence_mismatch"] += 1
                    failures.append(
                        f"final grad participation mismatch for {name}: "
                        f"candidate_none={gc is None} reference_none={gr is None}")
                if gc is None and name not in declared_no_grad:
                    failures.append(f"candidate final grad missing/None for {name} (not declared no-grad)")
                if gr is None and name not in declared_no_grad:
                    failures.append(f"reference final grad missing/None for {name} (not declared no-grad)")
            if torch.is_tensor(gc) and torch.is_tensor(gr):
                final_grads_info["checked"] += 1
            if name in declared_no_grad and (torch.is_tensor(gc) or torch.is_tensor(gr)):
                failures.append(f"final grad present for declared no-grad parameter {name}")

    # Validate saved final optimizer state for BOTH sides: dict shape, key set
    # against participating parameters, Tensor leaves, shapes, and finiteness.
    final_state_info = {"reference_present": False, "candidate_present": False,
                        "tensors_checked": 0, "reference_tensors_checked": 0,
                        "nonfinite": 0, "reference_nonfinite": 0,
                        "type_errors": 0, "key_mismatch": 0,
                        "shape_errors": 0, "dtype_mismatch": 0}
    ref_os = R.get("optimizer_state")
    cand_os = C.get("optimizer_state")
    final_state_info["reference_present"] = isinstance(ref_os, dict)
    final_state_info["candidate_present"] = isinstance(cand_os, dict)
    expected_state_names = set(names) - declared_no_grad if isinstance(names_C, list) else set()
    if not final_state_info["candidate_present"]:
        failures.append("candidate final optimizer_state missing/untested")
    elif not final_state_info["reference_present"]:
        failures.append("reference final optimizer_state missing")
    else:
        for side, os_dict, payload in (("reference", ref_os, R), ("candidate", cand_os, C)):
            pnames = payload.get("names") if isinstance(payload.get("names"), list) else []
            pparams = payload.get("params") if isinstance(payload.get("params"), list) else []
            shape_by_name = {n: tuple(t.shape) for n, t in zip(pnames, pparams) if torch.is_tensor(t)}
            keys = set(os_dict.keys())
            missing = expected_state_names - keys
            extra = keys - expected_state_names
            if missing:
                final_state_info["key_mismatch"] += len(missing)
                failures.append(f"{side} final optimizer_state missing entries for parameters: {sorted(missing)[:5]}")
            if extra:
                final_state_info["key_mismatch"] += len(extra)
                failures.append(f"{side} final optimizer_state unexpected entries: {sorted(extra)[:5]}")
            for name in sorted(keys):
                entry = os_dict.get(name)
                if not isinstance(entry, dict):
                    final_state_info["key_mismatch"] += 1
                    failures.append(
                        f"{side} final optimizer_state entry {name} has invalid type "
                        f"{type(entry).__name__} (expected dict)")
                    continue
                if not entry:
                    failures.append(f"{side} final optimizer_state entry for {name} is empty")
                for key, value in sorted(entry.items()):
                    if not torch.is_tensor(value):
                        final_state_info["type_errors"] += 1
                        failures.append(
                            f"{side} final optimizer_state {name}.{key} has invalid type "
                            f"{type(value).__name__} (expected Tensor)")
                        continue
                    if side == "candidate":
                        final_state_info["tensors_checked"] += 1
                    else:
                        final_state_info["reference_tensors_checked"] += 1
                    shape = tuple(value.shape)
                    if key in ("exp_avg", "exp_avg_sq") and name in shape_by_name:
                        if shape != shape_by_name[name]:
                            final_state_info["shape_errors"] = final_state_info.get("shape_errors", 0) + 1
                            failures.append(
                                f"{side} final optimizer_state {name}.{key} shape {shape} "
                                f"!= param shape {shape_by_name[name]}")
                    elif key == "step" and value.numel() != 1:
                        final_state_info["shape_errors"] = final_state_info.get("shape_errors", 0) + 1
                        failures.append(f"{side} final optimizer_state {name}.step shape {shape} is not scalar")
                    nf = tensor_nonfinite_count(value)
                    if nf:
                        if side == "candidate":
                            final_state_info["nonfinite"] += nf
                        else:
                            final_state_info["reference_nonfinite"] += nf
                        failures.append(f"{side} final optimizer_state non-finite in {name}.{key}: {nf} elements")
        for name in sorted(set(cand_os.keys()) & set(ref_os.keys())):
            cs = cand_os.get(name)
            rs = ref_os.get(name)
            if not isinstance(cs, dict) or not isinstance(rs, dict):
                continue
            if set(cs.keys()) != set(rs.keys()):
                final_state_info["key_mismatch"] += 1
                failures.append(
                    f"candidate final optimizer_state keys differ for {name}: "
                    f"{sorted(cs.keys())} vs {sorted(rs.keys())}")
            for key in sorted(set(cs.keys()) & set(rs.keys())):
                cv, rv = cs.get(key), rs.get(key)
                if torch.is_tensor(cv) and torch.is_tensor(rv):
                    if tuple(cv.shape) != tuple(rv.shape):
                        final_state_info["shape_errors"] += 1
                        failures.append(
                            f"candidate/ref final optimizer_state shape differs for {name}.{key}: "
                            f"{tuple(cv.shape)} vs {tuple(rv.shape)}")
                    if cv.dtype != rv.dtype:
                        final_state_info["dtype_mismatch"] += 1
                        failures.append(
                            f"candidate/ref final optimizer_state dtype differs for {name}.{key}: "
                            f"candidate={cv.dtype} reference={rv.dtype}")

    expected_grad_checked = len(names) - len(declared_no_grad) if isinstance(names_C, list) else None
    expected_param_checked = len(names) if isinstance(names_C, list) else None
    expected_state_checked = tensor_leaf_count(ref_os) if final_state_info["reference_present"] else None
    expected_checks = {
        "grad_tensors_checked": expected_grad_checked,
        "params_tensors_checked": expected_param_checked,
        "optimizer_state_tensors_checked": expected_state_checked,
    }

    rel = []
    first_over = None
    step_diag = []
    first_count_issue = {}
    first_ref_state_issue = None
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
                for key, expected in expected_checks.items():
                    val = rec.get(key)
                    ok_count = is_uint(val) and (expected is None or val == expected)
                    if not ok_count and key not in first_count_issue:
                        first_count_issue[key] = (rec.get("step"), val, expected)
            else:
                # Archived native summaries record total optimizer-state
                # tensors; validate it against the actual final-state set.
                rv = rec.get("optimizer_state_items")
                ok_ref = is_uint(rv) and (expected_state_checked is None or rv == expected_state_checked)
                if not ok_ref and first_ref_state_issue is None:
                    first_ref_state_issue = (rec.get("step"), rv, expected_state_checked)
        step_diag.append({
            "step": t.get("step"),
            "grad_nonfinite": t.get("grad_nonfinite"),
            "params_nonfinite": t.get("params_nonfinite"),
            "optimizer_state_nonfinite": t.get("optimizer_state_nonfinite"),
            "grad_tensors_checked": t.get("grad_tensors_checked"),
            "params_tensors_checked": t.get("params_tensors_checked"),
            "optimizer_state_tensors_checked": t.get("optimizer_state_tensors_checked"),
        })
        if not finite(t.get("step_loss_mean")) or not finite(r.get("step_loss_mean")):
            failures.append("non-finite step loss")
            break
        v = abs(t["step_loss_mean"] - r["step_loss_mean"]) / max(abs(r["step_loss_mean"]), 1e-12)
        rel.append(v)
        if first_over is None and v > loss_limit:
            first_over = {"step": t.get("step"), "native_loss": r.get("step_loss_mean"),
                          "candidate_loss": t.get("step_loss_mean"), "rel": v}
    for key in ("grad_tensors_checked", "params_tensors_checked", "optimizer_state_tensors_checked"):
        if key in first_count_issue:
            step, val, expected = first_count_issue[key]
            failures.append(
                f"candidate step {step} {key}={val!r} != expected {expected} "
                "(first unchecked/mismatched step/category)")
    if first_ref_state_issue is not None:
        step, val, expected = first_ref_state_issue
        failures.append(
            f"reference step {step} optimizer_state_items={val!r} != expected {expected} "
            "(first unchecked/mismatched step/category)")

    loss_max = max(rel, default=0.0)
    if loss_max > loss_limit:
        failures.append(f"per-step loss rel max {loss_max:.6f} above {loss_limit}")
    else:
        notes.append(f"per-step loss rel max {loss_max:.6f} <= {loss_limit}")

    worst_rel, worst_name, worst_abs, worst_abs_name = 0.0, None, 0.0, None
    nonfinite = 0
    for name, x, y in zip(R["names"], C["params"], R["params"]):
        if not torch.is_tensor(x) or not torch.is_tensor(y) or tuple(x.shape) != tuple(y.shape):
            failures.append(f"final parameter type/shape differs for {name}")
            continue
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
        "expected_checks": expected_checks,
        "declared_no_grad_params": sorted(declared_no_grad),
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

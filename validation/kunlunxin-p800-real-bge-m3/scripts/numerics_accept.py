#!/usr/bin/env python3
"""Formal numerics acceptance entry (issue #9 section 3, last paragraph).

Reads an acceptance manifest that names the frozen criteria files and the evidence files of every
check, and prints one verdict per check plus an overall verdict:

  PASS     the evidence exists, is aligned, and satisfies every frozen rule
  FAIL     evidence that exists but is misaligned / non-finite / breaks a frozen rule
  PENDING  the check has not been run (its evidence file is absent), or the criteria are not yet
           signed off by the owner -- a proposed criterion can never produce an overall PASS
  BLOCKED  a recorded platform block (file present and names the blocker) prevented the run

Exit 0 only when the overall verdict is PASS; 1 when any check FAILs; 3 otherwise. Nothing here turns
PENDING or BLOCKED into a pass, and a missing file is never read as success.

    python3 numerics_accept.py --manifest acceptance.json --out verdict.json
    python3 numerics_accept.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys


def load(path: str):
    if not os.path.exists(path):
        return None, f"missing file {path}"
    try:
        return json.load(open(path)), None
    except Exception as error:  # noqa: BLE001
        return None, f"unreadable {path}: {type(error).__name__}: {error}"


def check_fixed(path: str, expected_batches: list | None, expected_rules: list | None,
                expected_criteria_version: str | None = None) -> tuple[str, list[str]]:
    """A fixed-step comparison is complete only if it covers the declared batch set and every
    batch carries the full frozen rule set.  A truncated evidence file must not pass merely because
    the remaining batches are clean.
    """
    d, err = load(path)
    if d is None:
        return "PENDING", [err]
    if d.get("errors"):
        return "FAIL", d["errors"]
    if not expected_batches or not expected_rules:
        return "PENDING", ["manifest does not declare expected_batches/expected_rules: completeness cannot be checked"]
    expected_batches = [int(x) for x in expected_batches]
    expected_rules = [str(x) for x in expected_rules]
    expected_set, expected_rule_set = set(expected_batches), set(expected_rules)
    batches = d.get("batches") or []
    verdicts = d.get("verdicts") or []
    if not batches:
        return "FAIL", ["no batches compared"]
    if not verdicts:
        return "FAIL", ["no criteria applied (observation only)"]

    def index_problem(label: str, indices: list) -> tuple[str, list[str]] | None:
        if len(indices) != len(set(indices)):
            return "FAIL", [f"{label} contain duplicate batch indices: {indices}"]
        missing = sorted(expected_set - set(indices))
        extra = sorted(set(indices) - expected_set)
        if missing or extra:
            detail = []
            if missing:
                detail.append(f"missing batches {missing}")
            if extra:
                detail.append(f"unexpected batches {extra}")
            # A missing batch is absent evidence; an extra batch is a contradiction.
            return ("PENDING" if missing else "FAIL"), [f"{label}: " + ", ".join(detail)]
        return None

    problem = index_problem("batches", [b.get("index") for b in batches])
    if problem:
        return problem
    problem = index_problem("verdicts", [v.get("index") for v in verdicts])
    if problem:
        return problem
    if len(batches) != len(expected_batches) or len(verdicts) != len(expected_batches):
        return "FAIL", [f"expected {len(expected_batches)} batches/verdicts, got {len(batches)}/{len(verdicts)}"]

    by_index = {v.get("index"): v for v in verdicts}
    failures, pending = [], []
    for batch in batches:
        index = batch.get("index")
        batch_verdicts = batch.get("verdicts")
        if not isinstance(batch_verdicts, list) or not batch_verdicts:
            pending.append(f"batch {index}: no rule verdicts")
            continue
        rules = [x.get("rule") for x in batch_verdicts]
        if len(rules) != len(set(rules)):
            failures.append(f"batch {index}: duplicate rule names in its verdicts")
        missing = sorted(expected_rule_set - set(rules))
        extra = sorted(set(rules) - expected_rule_set)
        if missing:
            pending.append(f"batch {index}: missing frozen rules {missing}")
        if extra:
            failures.append(f"batch {index}: unexpected rules {extra}")
        for x in batch_verdicts:
            if x.get("result") not in ("PASS", "FAIL"):
                failures.append(f"batch {index}: rule {x.get('rule')} has result {x.get('result')!r}")
        top = by_index.get(index) or {}
        results = top.get("results")
        if not isinstance(results, dict):
            failures.append(f"batch {index}: top-level verdict has no results")
            continue
        if set(results) != expected_rule_set:
            missing_top = sorted(expected_rule_set - set(results))
            extra_top = sorted(set(results) - expected_rule_set)
            if missing_top:
                pending.append(f"batch {index}: top-level verdict missing rules {missing_top}")
            if extra_top:
                failures.append(f"batch {index}: top-level verdict has unexpected rules {extra_top}")
        for rule, result in results.items():
            if result not in ("PASS", "FAIL"):
                failures.append(f"batch {index}: top-level rule {rule} has result {result!r}")
        for x in batch_verdicts:
            if results.get(x.get("rule")) != x.get("result"):
                failures.append(f"batch {index}: rule {x.get('rule')} disagrees between batch and top-level verdicts")

    if failures:
        return "FAIL", failures
    if pending:
        return "PENDING", pending
    failed = [f"batch {b.get('index')}: {rule}" for b in batches
              for x in b.get("verdicts", []) for rule, result in [(x.get("rule"), x.get("result"))] if result == "FAIL"]
    if failed:
        return "FAIL", failed
    if d.get("overall") != "PASS":
        return "FAIL", [f"comparator overall is {d.get('overall')}"]
    if expected_criteria_version is not None and d.get("criteria_version") != expected_criteria_version:
        return "FAIL", [f"criteria version {d.get('criteria_version')!r} does not match the declared {expected_criteria_version!r}"]
    if d.get("ref_model_sha16") != d.get("tgt_model_sha16"):
        return "FAIL", ["model checkpoint hash differs between the compared runs"]
    return "PASS", [f"{len(batches)} batches, full frozen rule set ({len(expected_rules)} rules), criteria {d.get('criteria_version')}"]


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def check_replay(path: str, rules: dict) -> tuple[str, list[str]]:
    d, err = load(path)
    if d is None:
        return "PENDING", [err]
    if d.get("failures"):
        return "FAIL", d["failures"]
    seq = d.get("cases", {}).get("real_sequence")
    if not seq:
        return "FAIL", ["no real-sequence replay"]
    if d.get("stock_fused_flag") is not False:
        return "FAIL", ["the stock replay did not run the unfused optimizer"]
    if d.get("fused_fused_flag") is not True:
        return "FAIL", ["the fused replay did not run the fused optimizer"]
    if d.get("steps") != len(seq):
        return "FAIL", [f"step count {len(seq)} differs from the recorded {d.get('steps')}"]

    limit = float(rules["param_l2_rel_vs_reference_max"]["max"])
    labels = ("stock_vs_R2", "fused_vs_R2", "stock_vs_R1", "fused_vs_R1", "R2_vs_R1",
              "m_stock_vs_R2", "m_fused_vs_R2", "v_stock_vs_R2", "v_fused_vs_R2")
    failures, maxima = [], {"stock": 0.0, "fused": 0.0}
    for rec in seq:
        step = rec.get("step")
        if rec.get("stock_replay_equals_capture") is not True:
            failures.append(f"step {step}: stock replay differs from the captured native trajectory")
        summary = rec.get("summary")
        if not isinstance(summary, dict):
            failures.append(f"step {step}: no per-step summary")
            continue
        if summary.get("step_counters_equal") is not True:
            failures.append(f"step {step}: step counters of stock, fused and the reference differ")
        if summary.get("nonfinite", 0) != 0:
            failures.append(f"step {step}: {summary.get('nonfinite')} non-finite values in a parameter or moment")
        if summary.get("zero_ref_mismatch", 0) != 0:
            failures.append(f"step {step}: a non-zero difference was measured against a zero reference")
        for label in labels:
            block = summary.get(label)
            if not isinstance(block, dict):
                failures.append(f"step {step}: no {label} summary")
                continue
            if block.get("nonfinite", 0) != 0:
                failures.append(f"step {step}: {label} has {block.get('nonfinite')} non-finite values")
            if block.get("zero_ref_mismatch", 0) != 0:
                failures.append(f"step {step}: {label} differs from a zero reference")
            for key in ("l2_rel_max", "max_abs"):
                value = block.get(key)
                if value is not None and not _finite(value):
                    failures.append(f"step {step}: {label}.{key} is not finite ({value!r})")
        for label, key in (("stock_vs_R2", "stock"), ("fused_vs_R2", "fused")):
            block = summary.get(label)
            if not isinstance(block, dict):
                continue
            value = block.get("l2_rel_max")
            if value is None:
                # Only acceptable when every reference norm was zero and the absolute difference
                # is zero; zero_ref_mismatch above already catches a non-zero difference.
                if block.get("max_abs") not in (0, 0.0):
                    failures.append(f"step {step}: {label} has no relative error and max_abs {block.get('max_abs')!r}")
            elif not _finite(value):
                failures.append(f"step {step}: {label} l2_rel_max is not finite ({value!r})")
            elif value > limit:
                failures.append(f"step {step}: {label} parameter difference {value:.6g} above {limit}")
            else:
                maxima[key] = max(maxima[key], float(value))

    # A parameter without a gradient must stay untouched, get no state, and start its own counter
    # only at its first gradient (the captured pooler weights are in this class).
    ng = d.get("cases", {}).get("no_grad_param", {})
    for impl in ("stock", "fused"):
        x = ng.get(impl) or {}
        prefix = f"no-grad {impl}"
        if x.get("untouched_while_no_grad") is not True:
            failures.append(f"{prefix}: parameter changed while it had no gradient")
        if x.get("first_update_at_step") != 3:
            failures.append(f"{prefix}: first update at step {x.get('first_update_at_step')!r}, expected 3")
        if x.get("steps_param0") != 3 or x.get("steps_param1") != 5:
            failures.append(f"{prefix}: final step counters {x.get('steps_param0')!r}/{x.get('steps_param1')!r}, expected 3/5")
        if x.get("state_present_param0") != [False, False, True, True, True]:
            failures.append(f"{prefix}: moment state created at {x.get('state_present_param0')!r}, expected [False, False, True, True, True]")
        if x.get("state_created_only_with_grad") is not True:
            failures.append(f"{prefix}: state exists before the first gradient")

    # A continuation from the captured non-zero moments must reproduce every captured parameter
    # and keep the per-step counters aligned.
    rows = d.get("cases", {}).get("nonzero_momentum") or []
    expected_rows = max(0, int(d.get("steps") or 0) - 3)
    if len(rows) != expected_rows:
        failures.append(f"non-zero-momentum case has {len(rows)} steps, expected {expected_rows}")
    for row in rows:
        step = row.get("step")
        if row.get("steps_equal") is not True:
            failures.append(f"non-zero-momentum step {step}: step counters differ")
        if row.get("stock_params_equal_capture") is not True:
            failures.append(f"non-zero-momentum step {step}: stock replay does not reproduce the captured parameters")
        if row.get("captured_native_m_equals_stock_m") is False:
            failures.append(f"non-zero-momentum step {step}: stock moment differs from the captured native moment")
    if failures:
        return "FAIL", failures
    return "PASS", [f"{d['steps']} steps replayed; stock replay == capture on every step",
                    f"max parameter l2_rel vs R2: stock {maxima['stock']:.3e}, fused {maxima['fused']:.3e}"]


EXPECTED_TRAJECTORY = ("native", "native_r2", "gemm", "opt", "gelu", "all", "gelu_gemm")


def check_trajectory(paths: dict, rules: dict) -> tuple[str, list[str]]:
    import torch

    runs, failures, pending = {}, [], []
    for cfg in EXPECTED_TRAJECTORY:
        path = paths["runs"].get(cfg)
        if not path:
            pending.append(f"{cfg}: no summary in the manifest")
            continue
        d, err = load(path)
        if d is None:
            pending.append(err)
            continue
        runs[cfg] = d
    if "native" not in runs:
        return "PENDING", pending or ["no native trajectory summary"]
    ref = runs["native"]

    # noise floor: the criteria require a same-seed native rerun with identical loss/param/grad
    # digests.  Without it the trajectory check is PENDING, not PASS.
    r2 = runs.get("native_r2")
    if r2 is None:
        pending.append("native same-seed rerun not run: noise floor unknown (criteria rule native_same_seed_rerun_identical)")
    else:
        same = (r2.get("input_fingerprint_all_consumed_sha16") == ref["input_fingerprint_all_consumed_sha16"]
                and len(r2.get("steps_record", [])) == len(ref.get("steps_record", []))
                and all(a["step_loss_mean"] == b["step_loss_mean"] and a["param_sha_16"] == b["param_sha_16"]
                        and a["grad_sha_16"] == b["grad_sha_16"]
                        for a, b in zip(r2["steps_record"], ref["steps_record"])))
        if not same:
            failures.append("native same-seed rerun differs in loss/parameter/gradient digests: the noise floor is not zero")

    notes = []
    if r2 is not None and not failures:
        notes.append("native same-seed rerun: loss/param/grad digests identical on every step (noise floor 0)")
    loss_limit = float(rules["loss_rel_max_per_step"]["max"])
    for cfg in EXPECTED_TRAJECTORY:
        if cfg not in runs or cfg == "native_r2":
            continue
        d = runs[cfg]
        if d.get("failures"):
            failures.append(f"{cfg}: non-finite values recorded")
            continue
        if d.get("input_fingerprint_all_consumed_sha16") != ref.get("input_fingerprint_all_consumed_sha16"):
            failures.append(f"{cfg}: consumed input stream differs from native ({d.get('input_fingerprint_all_consumed_sha16')} vs {ref.get('input_fingerprint_all_consumed_sha16')})")
            continue
        if d.get("initial_param_sha16") != ref.get("initial_param_sha16"):
            failures.append(f"{cfg}: initial parameters differ from native")
            continue
        if (d.get("optimizer_impl") or {}).get("fused") != (cfg in ("opt", "all")):
            failures.append(f"{cfg}: optimizer implementation actually run is fused={(d.get('optimizer_impl') or {}).get('fused')}, unexpected for this configuration")
            continue
        if len(d.get("steps_record", [])) != len(ref.get("steps_record", [])):
            failures.append(f"{cfg}: step count differs")
            continue
        rel = []
        for t, r in zip(d["steps_record"], ref["steps_record"]):
            if not _finite(t.get("step_loss_mean")) or not _finite(r.get("step_loss_mean")):
                failures.append(f"{cfg}: non-finite step loss")
                break
            rel.append(abs(t["step_loss_mean"] - r["step_loss_mean"]) / max(abs(r["step_loss_mean"]), 1e-12))
        else:
            if max(rel, default=0.0) > loss_limit:
                failures.append(f"{cfg}: per-step loss relative difference {max(rel):.4f} above {loss_limit}")
            notes.append(f"{cfg}: fingerprint {d['input_fingerprint_all_consumed_sha16']} over {d['consumed_micro_batches_count']} micro-batches")

    # final parameters: prefer the compact record when the multi-GiB states are not archived.  The
    # record is bound to each run's own last-step digest directly -- a boolean in the file is not
    # trusted, and neither is an empty or partial configuration map.
    fc_path = paths.get("final_compare")
    if fc_path:
        fc, err = load(fc_path)
        if fc is None:
            pending.append(err)
        else:
            native_last = (ref.get("steps_record") or [{}])[-1].get("param_sha_16")
            if fc.get("native_param_sha16") != native_last:
                failures.append(f"native final-state digest {fc.get('native_param_sha16')!r} does not match the native summary {native_last!r}")
            cfg_rec = fc.get("configs")
            if not isinstance(cfg_rec, dict) or not cfg_rec:
                pending.append("final-state record has no configurations (raw final tensors not archived)")
            else:
                expected = [c for c in EXPECTED_TRAJECTORY if c != "native"]
                missing = [c for c in expected if c not in cfg_rec]
                extra = [c for c in cfg_rec if c not in expected]
                if missing:
                    pending.append(f"final-state record is missing {', '.join(missing)}")
                if extra:
                    failures.append(f"final-state record has unexpected configurations: {', '.join(sorted(extra))}")
                for cfg in expected:
                    r = cfg_rec.get(cfg)
                    if not isinstance(r, dict) or cfg not in runs:
                        continue
                    last = (runs[cfg].get("steps_record") or [{}])[-1].get("param_sha_16")
                    if not isinstance(r.get("param_sha16"), str):
                        pending.append(f"{cfg}: no final-state digest")
                    elif r["param_sha16"] != last:
                        failures.append(f"{cfg}: final-state digest {r['param_sha16']} does not match the last-step digest {last}")
                    if r.get("matches_summary") is not True:
                        failures.append(f"{cfg}: final state is not bound to its summary")
                    if r.get("names_equal") is not True:
                        failures.append(f"{cfg}: final parameter names/order differ from native")
                    for key, rule in (("param_l2_rel_max", "param_l2_rel_max_per_tensor"), ("param_max_abs", "param_max_abs")):
                        value = r.get(key)
                        if value is None:
                            pending.append(f"{cfg}: no {key}")
                        elif not _finite(value):
                            failures.append(f"{cfg}: {key} is not finite ({value!r})")
                        elif cfg == "native_r2" and float(value) != 0.0:
                            failures.append(f"{cfg}: same-seed rerun final state is not identical ({key} {value})")
                        elif float(value) > float(rules[rule]["max"]):
                            failures.append(f"{cfg}: {key} {value:.6f} above {rules[rule]['max']}")
                    if cfg != "native_r2" and _finite(r.get("param_l2_rel_max")) and _finite(r.get("param_max_abs")):
                        notes.append(f"{cfg}: final param l2_rel max {r['param_l2_rel_max']:.6f}, max_abs {r['param_max_abs']:.6f}")
            if failures:
                return "FAIL", failures
            if pending:
                return "PENDING", pending
            return "PASS", notes

    # fallback: compare the full states directly when they are present.
    finals = {}
    for cfg in EXPECTED_TRAJECTORY:
        path = paths.get("final", {}).get(cfg)
        if not path:
            continue
        if not os.path.exists(path):
            pending.append(f"{cfg}: missing final state {path}")
            continue
        finals[cfg] = torch.load(path, map_location="cpu", weights_only=False)
    if "native" not in finals:
        return "PENDING", pending + ["no native final state: final-parameter rules cannot be evaluated"]
    ref_names, ref_params = finals["native"]["names"], finals["native"]["params"]
    param_notes = []
    for cfg in EXPECTED_TRAJECTORY:
        if cfg == "native" or cfg not in finals:
            continue
        st = finals[cfg]
        if st["names"] != ref_names:
            failures.append(f"{cfg}: final parameter names/order differ from native")
            continue
        worst_rel, worst_abs = 0.0, 0.0
        for a, b in zip(st["params"], ref_params):
            x = a.detach().to(torch.float64).flatten()
            y = b.detach().to(torch.float64).flatten()
            if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
                failures.append(f"{cfg}: non-finite final parameters")
                break
            d = x - y
            ny = float(y.norm())
            if ny > 0:
                worst_rel = max(worst_rel, float(d.norm()) / ny)
            worst_abs = max(worst_abs, float(d.abs().max()) if d.numel() else 0.0)
        else:
            param_notes.append(f"{cfg}: final param l2_rel max {worst_rel:.6f}, max_abs {worst_abs:.6f}")
            if worst_rel > rules["param_l2_rel_max_per_tensor"]["max"]:
                failures.append(f"{cfg}: final parameter l2_rel {worst_rel:.6f} above {rules['param_l2_rel_max_per_tensor']['max']}")
            if worst_abs > rules["param_max_abs"]["max"]:
                failures.append(f"{cfg}: final parameter max_abs {worst_abs:.6f} above {rules['param_max_abs']['max']}")
    if failures:
        return "FAIL", failures
    if pending:
        return "PENDING", pending
    notes.extend(param_notes)
    return "PASS", notes


def judge(manifest: dict, base: str) -> dict:
    out = {"manifest": manifest.get("name"), "criteria_signoff": manifest.get("criteria_signoff"), "checks": [], "overall": None}
    verdicts = []
    for chk in manifest["checks"]:
        kind, paths = chk["kind"], chk.get("evidence", {})
        if kind == "fixed":
            expected_version = None
            if chk.get("criteria"):
                cd, cerr = load(os.path.join(base, chk["criteria"]))
                if cd is None:
                    out["checks"].append({"id": chk["id"], "kind": kind, "verdict": "PENDING", "evidence": chk["criteria"], "notes": [cerr]})
                    verdicts.append("PENDING"); continue
                expected_version = cd.get("version")
            for pair, rel in paths.items():
                v, notes = check_fixed(os.path.join(base, rel), chk.get("expected_batches"), chk.get("expected_rules"), expected_version)
                out["checks"].append({"id": f"{chk['id']}:{pair}", "kind": kind, "verdict": v, "evidence": rel, "notes": notes})
                verdicts.append(v)
        elif kind == "replay":
            rrules = chk.get("rules", {"param_l2_rel_vs_reference_max": {"max": 0.01}})
            if chk.get("criteria"):
                cd, cerr = load(os.path.join(base, chk["criteria"]))
                if cd is None:
                    out["checks"].append({"id": chk["id"], "kind": kind, "verdict": "PENDING", "evidence": chk["criteria"], "notes": [cerr]})
                    verdicts.append("PENDING"); continue
                rrules = cd["rules"]
            v, notes = check_replay(os.path.join(base, paths["replay"]), rrules)
            out["checks"].append({"id": chk["id"], "kind": kind, "verdict": v, "evidence": paths["replay"], "notes": notes}); verdicts.append(v)
        elif kind == "trajectory":
            trules = chk.get("rules")
            if chk.get("criteria"):
                cd, cerr = load(os.path.join(base, chk["criteria"]))
                if cd is None:
                    out["checks"].append({"id": chk["id"], "kind": kind, "verdict": "PENDING", "evidence": chk["criteria"], "notes": [cerr]})
                    verdicts.append("PENDING"); continue
                trules = cd["rules"]
            v, notes = check_trajectory({"runs": {c: os.path.join(base, p) for c, p in paths["runs"].items()},
                                         "final": {c: os.path.join(base, p) for c, p in paths.get("final", {}).items()},
                                         "final_compare": os.path.join(base, paths["final_compare"]) if paths.get("final_compare") else None}, trules)
            out["checks"].append({"id": chk["id"], "kind": kind, "verdict": v, "evidence": paths["runs"], "notes": notes}); verdicts.append(v)
        elif kind == "blocked":
            d, err = load(os.path.join(base, paths["record"]))
            v = "BLOCKED" if (d and d.get("blocker")) else ("FAIL" if d is None else "FAIL")
            out["checks"].append({"id": chk["id"], "kind": kind, "verdict": v, "evidence": paths["record"], "notes": [err] if err else [d.get("blocker")]})
            verdicts.append(v)
    if "FAIL" in verdicts:
        out["overall"] = "FAIL"
    elif out["criteria_signoff"] != "owner-signed-off":
        out["overall"] = "PENDING"   # proposed criteria can never yield PASS
    elif all(v == "PASS" for v in verdicts) and verdicts:
        out["overall"] = "PASS"
    else:
        out["overall"] = "BLOCKED" if "BLOCKED" in verdicts and all(v in ("PASS", "BLOCKED") for v in verdicts) else "PENDING"
    out["exit"] = {"PASS": 0, "FAIL": 1}.get(out["overall"], 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest"); ap.add_argument("--out"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    m, err = load(a.manifest)
    if m is None:
        print("error:", err); return 1
    res = judge(m, os.path.dirname(os.path.abspath(a.manifest)))
    json.dump(res, open(a.out, "w"), indent=1)
    for c in res["checks"]:
        print(f"{c['verdict']:<8} {c['id']:<40} {'; '.join(str(n)[:140] for n in c['notes'][:3])}")
    print(f"overall {res['overall']} (criteria sign-off: {res['criteria_signoff']}); exit {res['exit']}")
    return res["exit"]


def selftest() -> int:
    import tempfile
    ok = True
    def expect(cond, name):
        nonlocal ok
        ok &= bool(cond); print(("  ok   " if cond else "  FAIL ") + name)
    with tempfile.TemporaryDirectory() as d:
        fixed_batches = [0, 1]
        fixed_rules = ["nonfinite", "loss_rel"]

        def fixed_doc(indices=None, rules=None):
            indices = fixed_batches if indices is None else indices
            rules = fixed_rules if rules is None else rules
            batches, verdicts = [], []
            for index in indices:
                batch_verdicts = [{"rule": r, "value": 0.0, "result": "PASS", "detail": ""} for r in rules]
                batches.append({"index": index, "verdicts": batch_verdicts})
                verdicts.append({"index": index, "results": {r: "PASS" for r in rules}})
            return {"errors": [], "batches": batches, "verdicts": verdicts, "overall": "PASS",
                    "ref_model_sha16": "x", "tgt_model_sha16": "x", "criteria_version": "v1"}

        def fixed_manifest(evidence="g.json", expected=True):
            chk = {"id": "fixed", "kind": "fixed", "evidence": {"a_vs_b": evidence}}
            if expected:
                chk.update({"expected_batches": fixed_batches, "expected_rules": fixed_rules})
            return {"name": "t", "criteria_signoff": "owner-signed-off", "checks": [chk]}

        man = fixed_manifest(evidence="missing.json")
        json.dump(man, open(f"{d}/m.json", "w"))
        r = judge(man, d)
        expect(r["checks"][0]["verdict"] == "PENDING" and r["exit"] == 3, "missing evidence is PENDING with a non-zero exit, never a pass")
        good = fixed_doc()
        json.dump(good, open(f"{d}/g.json", "w"))
        man["checks"][0]["evidence"] = {"a_vs_b": "g.json"}
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "PASS" and r["overall"] == "PASS" and r["exit"] == 0, "satisfied frozen rule with sign-off is PASS")
        man["criteria_signoff"] = "pending"; r = judge(man, d); expect(r["overall"] == "PENDING" and r["exit"] == 3, "same evidence without owner sign-off is PENDING")
        bad = fixed_doc(); bad["verdicts"][0]["results"]["nonfinite"] = "FAIL"; bad["batches"][0]["verdicts"][0]["result"] = "FAIL"; bad["overall"] = "FAIL"
        json.dump(bad, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "FAIL" and r["exit"] == 1, "a broken frozen rule is FAIL")
        mis = fixed_doc(); mis["errors"] = ["input fingerprints differ"]; json.dump(mis, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "FAIL", "misaligned inputs are FAIL")
        obs = fixed_doc(); del obs["verdicts"]; json.dump(obs, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "FAIL", "observation without criteria is not a pass")
        miss = fixed_doc(indices=[0]); json.dump(miss, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "PENDING", "a missing expected batch is PENDING, not PASS")
        empty = fixed_doc(); empty["batches"][0]["verdicts"] = []; empty["verdicts"][0]["results"] = {}
        json.dump(empty, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "PENDING", "empty rule results are PENDING, not PASS")
        dup = fixed_doc(); dup["batches"].append(dup["batches"][0]); dup["verdicts"].append(dup["verdicts"][0])
        json.dump(dup, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "FAIL", "duplicate batch/verdict indices are FAIL")
        extra = fixed_doc(indices=[0, 1, 2]); json.dump(extra, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "FAIL", "an unexpected extra batch is FAIL")
        mismatch = fixed_doc(); del mismatch["verdicts"][0]["results"]["loss_rel"]
        json.dump(mismatch, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "FAIL", "batch/top-level rule disagreement is FAIL")
        json.dump(good, open(f"{d}/g.json", "w")); man = fixed_manifest(expected=False)
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "PENDING", "manifest without declared batches/rules is PENDING, not PASS")
        rep = {"failures": ["stock replay differs"], "cases": {"real_sequence": []}}; json.dump(rep, open(f"{d}/r.json", "w"))
        man2 = {"name": "t2", "criteria_signoff": "owner-signed-off", "checks": [{"id": "replay", "kind": "replay", "evidence": {"replay": "r.json"}}]}
        expect(judge(man2, d)["checks"][0]["verdict"] == "FAIL", "unfaithful replay is FAIL")
        man3 = {"name": "t3", "criteria_signoff": "owner-signed-off", "checks": [{"id": "b", "kind": "blocked", "evidence": {"record": "none.json"}}]}
        expect(judge(man3, d)["overall"] == "FAIL", "a blocked check without its record is FAIL, not BLOCKED")
        json.dump({"blocker": "F-P800-1"}, open(f"{d}/none.json", "w"))
        expect(judge(man3, d)["overall"] == "BLOCKED" and judge(man3, d)["exit"] == 3, "a recorded blocker is BLOCKED with a non-zero exit")
        # ---- replay counterexamples: a device NaN, a doctored NaN summary and the state /
        # continuation checks must all fail, while a clean replay passes.
        def replay_doc():
            labels = ("stock_vs_R2", "fused_vs_R2", "stock_vs_R1", "fused_vs_R1", "R2_vs_R1",
                      "m_stock_vs_R2", "m_fused_vs_R2", "v_stock_vs_R2", "v_fused_vs_R2")
            block = lambda: {"l2_rel_max": 0.0, "max_abs": 0.0, "nonfinite": 0, "zero_ref_mismatch": 0, "tensors": 1}
            seq = []
            for i in range(6):
                summary = {label: block() for label in labels}
                summary.update({"step_counters_equal": True, "nonfinite": 0, "zero_ref_mismatch": 0})
                seq.append({"step": i + 1, "stock_replay_equals_capture": True, "summary": summary})
            ng = {impl: {"untouched_while_no_grad": True, "first_update_at_step": 3, "steps_param0": 3, "steps_param1": 5,
                         "state_present_param0": [False, False, True, True, True], "state_created_only_with_grad": True}
                  for impl in ("stock", "fused")}
            rows = [{"step": 4 + i, "steps_equal": True, "stock_params_equal_capture": True,
                     "captured_native_m_equals_stock_m": None} for i in range(3)]
            return {"steps": 6, "failures": [], "stock_fused_flag": False, "fused_fused_flag": True,
                    "cases": {"real_sequence": seq, "no_grad_param": ng, "nonzero_momentum": rows}}
        replay_rules = {"param_l2_rel_vs_reference_max": {"max": 0.01}}
        rp = replay_doc(); json.dump(rp, open(f"{d}/rp.json", "w"))
        expect(check_replay(f"{d}/rp.json", replay_rules)[0] == "PASS", "clean replay is PASS")
        rp["cases"]["real_sequence"][0]["summary"]["fused_vs_R2"]["l2_rel_max"] = float("nan"); json.dump(rp, open(f"{d}/rp.json", "w"))
        expect(check_replay(f"{d}/rp.json", replay_rules)[0] == "FAIL", "replay NaN in fused_vs_R2 is FAIL, not PASS")
        rp = replay_doc(); rp["cases"]["real_sequence"][0]["summary"]["stock_vs_R2"]["nonfinite"] = 1; json.dump(rp, open(f"{d}/rp.json", "w"))
        expect(check_replay(f"{d}/rp.json", replay_rules)[0] == "FAIL", "replay non-finite count is FAIL")
        rp = replay_doc(); rp["cases"]["real_sequence"][2]["stock_replay_equals_capture"] = False; json.dump(rp, open(f"{d}/rp.json", "w"))
        expect(check_replay(f"{d}/rp.json", replay_rules)[0] == "FAIL", "unfaithful stock replay is FAIL")
        rp = replay_doc(); rp["cases"]["no_grad_param"]["stock"]["state_present_param0"] = [False, True, True, True, True]; json.dump(rp, open(f"{d}/rp.json", "w"))
        expect(check_replay(f"{d}/rp.json", replay_rules)[0] == "FAIL", "moment state created before the first gradient is FAIL")
        rp = replay_doc(); rp["cases"]["nonzero_momentum"][1]["stock_params_equal_capture"] = False; json.dump(rp, open(f"{d}/rp.json", "w"))
        expect(check_replay(f"{d}/rp.json", replay_rules)[0] == "FAIL", "non-zero-momentum continuation that misses the capture is FAIL")

        # ---- trajectory: compact final-state record, bound directly to each run's last digest.
        def trajectory_doc(fused, last):
            return {"failures": 0, "input_fingerprint_all_consumed_sha16": "fp", "initial_param_sha16": "init",
                    "optimizer_impl": {"fused": fused}, "consumed_micro_batches_count": 8,
                    "steps_record": [{"step_loss_mean": 1.0, "param_sha_16": "p0", "grad_sha_16": "g0"},
                                     {"step_loss_mean": 0.99, "param_sha_16": last, "grad_sha_16": "g1"}]}
        docs = {"native": trajectory_doc(False, "p1"), "native_r2": trajectory_doc(False, "p1")}
        for cfg in ("gemm", "opt", "gelu", "all", "gelu_gemm"):
            docs[cfg] = trajectory_doc(cfg in ("opt", "all"), "p1")
        for cfg, doc in docs.items():
            json.dump(doc, open(f"{d}/{cfg}.json", "w"))
        fc = {"native_param_sha16": "p1", "native_matches_summary": True,
              "configs": {cfg: {"names_equal": True, "matches_summary": True, "param_sha16": "p1",
                                "param_l2_rel_max": 0.0 if cfg == "native_r2" else 1e-6,
                                "param_max_abs": 0.0 if cfg == "native_r2" else 1e-7}
                          for cfg in ("native_r2", "gemm", "opt", "gelu", "all", "gelu_gemm")}}
        json.dump(fc, open(f"{d}/fc.json", "w"))
        man4 = {"name": "t4", "criteria_signoff": "owner-signed-off", "checks": [{"id": "traj", "kind": "trajectory",
                "rules": {"loss_rel_max_per_step": {"max": 0.05}, "param_l2_rel_max_per_tensor": {"max": 0.01},
                          "param_max_abs": {"max": 0.01}},
                "evidence": {"runs": {cfg: f"{cfg}.json" for cfg in docs}, "final_compare": "fc.json"}}]}
        expect(judge(man4, d)["checks"][0]["verdict"] == "PASS", "compact final-state record with matching digests is PASS")

        fc_empty = dict(fc); fc_empty["configs"] = {}; json.dump(fc_empty, open(f"{d}/fc.json", "w"))
        expect(judge(man4, d)["checks"][0]["verdict"] == "PENDING", "empty final-state configuration map is PENDING, not PASS")
        fc_missing = {"native_param_sha16": "p1", "configs": {k: v for k, v in fc["configs"].items() if k != "gemm"}}
        json.dump(fc_missing, open(f"{d}/fc.json", "w"))
        expect(judge(man4, d)["checks"][0]["verdict"] == "PENDING", "a missing candidate final state is PENDING, not PASS")
        fc_wrong = json.loads(json.dumps(fc)); fc_wrong["configs"]["gemm"]["param_sha16"] = "deadbeef"; fc_wrong["configs"]["gemm"]["matches_summary"] = True
        json.dump(fc_wrong, open(f"{d}/fc.json", "w"))
        expect(judge(man4, d)["checks"][0]["verdict"] == "FAIL", "a wrong final-state digest with matches_summary=true is FAIL")
        fc_nan = json.loads(json.dumps(fc)); fc_nan["configs"]["gemm"]["param_l2_rel_max"] = float("nan")
        json.dump(fc_nan, open(f"{d}/fc.json", "w"))
        expect(judge(man4, d)["checks"][0]["verdict"] == "FAIL", "a NaN final-state error is FAIL")
        json.dump(fc, open(f"{d}/fc.json", "w"))
        man4["checks"][0]["evidence"]["runs"].pop("native_r2")
        expect(judge(man4, d)["checks"][0]["verdict"] == "PENDING", "trajectory without a native rerun is PENDING, not PASS")
        man4["checks"][0]["evidence"]["runs"]["native_r2"] = "native_r2.json"
        fc_native = json.loads(json.dumps(fc)); fc_native["native_param_sha16"] = "deadbeef"
        json.dump(fc_native, open(f"{d}/fc.json", "w"))
        expect(judge(man4, d)["checks"][0]["verdict"] == "FAIL", "a native final-state digest that misses its summary is FAIL")
    print("selftest", "OK" if ok else "FAILED"); return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

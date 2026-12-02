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
import os
import sys


def load(path: str):
    if not os.path.exists(path):
        return None, f"missing file {path}"
    try:
        return json.load(open(path)), None
    except Exception as error:  # noqa: BLE001
        return None, f"unreadable {path}: {type(error).__name__}: {error}"


def check_fixed(path: str) -> tuple[str, list[str]]:
    d, err = load(path)
    if d is None:
        return "PENDING", [err]
    if d.get("errors"):
        return "FAIL", d["errors"]
    if not d.get("batches"):
        return "FAIL", ["no batches compared"]
    verdicts = d.get("verdicts")
    if not verdicts:
        return "FAIL", ["no criteria applied (observation only)"]
    failed = [f"batch {b.get('index')}: {rule}" for b in verdicts for rule, res in b.get("results", {}).items() if res == "FAIL"]
    if failed:
        return "FAIL", failed
    if d.get("overall") != "PASS":
        return "FAIL", [f"comparator overall is {d.get('overall')}"]
    if d["ref_model_sha16"] != d["tgt_model_sha16"]:
        return "FAIL", ["model checkpoint hash differs between the compared runs"]
    return "PASS", [f"{len(d['batches'])} batches, criteria {d.get('criteria_version')}"]


def check_replay(path: str, rules: dict) -> tuple[str, list[str]]:
    d, err = load(path)
    if d is None:
        return "PENDING", [err]
    if d.get("failures"):
        return "FAIL", d["failures"]
    if not d.get("cases", {}).get("real_sequence"):
        return "FAIL", ["no real-sequence replay"]
    limit = rules["param_l2_rel_vs_reference_max"]["max"]
    bad = [r["step"] for r in d["cases"]["real_sequence"] if (r["summary"]["stock_vs_R2"]["l2_rel_max"] or 0) > limit or (r["summary"]["fused_vs_R2"]["l2_rel_max"] or 0) > limit]
    if bad:
        return "FAIL", [f"step {s}: parameter difference against the fp64/bf16-storage reference above {limit}" for s in bad]
    ng = d["cases"].get("no_grad_param", {})
    if not (ng.get("stock", {}).get("untouched_while_no_grad") and ng.get("fused", {}).get("untouched_while_no_grad")):
        return "FAIL", ["a parameter without gradient was modified"]
    return "PASS", [f"{d['steps']} steps replayed; stock replay == capture on every step"]


def check_trajectory(paths: dict, rules: dict) -> tuple[str, list[str]]:
    import torch

    runs, notes = {}, []
    for cfg, path in paths["runs"].items():
        d, err = load(path)
        if d is None:
            return "PENDING", [err]
        runs[cfg] = d
    ref = runs["native"]
    # noise floor: the criteria require a same-seed native rerun with identical loss/param/grad
    # digests.  Without it the trajectory check is PENDING, not PASS.
    if "native_r2" in runs:
        r2 = runs["native_r2"]
        same = (r2.get("input_fingerprint_all_consumed_sha16") == ref["input_fingerprint_all_consumed_sha16"]
                and len(r2["steps_record"]) == len(ref["steps_record"])
                and all(a["step_loss_mean"] == b["step_loss_mean"] and a["param_sha_16"] == b["param_sha_16"]
                        and a["grad_sha_16"] == b["grad_sha_16"]
                        for a, b in zip(r2["steps_record"], ref["steps_record"])))
        if not same:
            return "FAIL", ["native same-seed rerun differs in loss/parameter/gradient digests: the noise floor is not zero"]
        notes.append("native same-seed rerun: loss/param/grad digests identical on every step (noise floor 0)")
    else:
        return "PENDING", ["native same-seed rerun not run: noise floor unknown (criteria rule native_same_seed_rerun_identical)"]
    for cfg, d in runs.items():
        if cfg == "native_r2":
            continue
        if d.get("failures"):
            return "FAIL", [f"{cfg}: non-finite values recorded"]
        if d["input_fingerprint_all_consumed_sha16"] != ref["input_fingerprint_all_consumed_sha16"]:
            return "FAIL", [f"{cfg}: consumed input stream differs from native ({d['input_fingerprint_all_consumed_sha16']} vs {ref['input_fingerprint_all_consumed_sha16']})"]
        if d["initial_param_sha16"] != ref["initial_param_sha16"]:
            return "FAIL", [f"{cfg}: initial parameters differ from native"]
        if d["optimizer_impl"]["fused"] != (cfg in ("opt", "all")):
            return "FAIL", [f"{cfg}: optimizer implementation actually run is fused={d['optimizer_impl']['fused']}, unexpected for this configuration"]
        notes.append(f"{cfg}: fingerprint {d['input_fingerprint_all_consumed_sha16']} over {d['consumed_micro_batches_count']} micro-batches")
    worst = {}
    for cfg, d in runs.items():
        if cfg == "native":
            continue
        if len(d["steps_record"]) != len(ref["steps_record"]):
            return "FAIL", [f"{cfg}: step count differs"]
        loss_rel = max(abs(t["step_loss_mean"] - r["step_loss_mean"]) / max(abs(r["step_loss_mean"]), 1e-12) for t, r in zip(d["steps_record"], ref["steps_record"]))
        worst[cfg] = {"loss_rel_max": loss_rel}
        if loss_rel > rules["loss_rel_max_per_step"]["max"]:
            return "FAIL", [f"{cfg}: per-step loss relative difference {loss_rel:.4f} above {rules['loss_rel_max_per_step']['max']}"]
    notes.append("per-step loss relative difference vs native: " + ", ".join(f"{c} {v['loss_rel_max']:.4f}" for c, v in worst.items()))

    # final parameters: prefer the compact record when the multi-GiB states are not archived.
    # The record is only trusted if every file still matches the per-step digest in its summary.
    fc_path = paths.get("final_compare")
    if fc_path:
        fc, err = load(fc_path)
        if fc is None:
            return "PENDING", [err]
        if not fc.get("native_matches_summary"):
            return "FAIL", ["native final state does not match the digest recorded in its summary"]
        for cfg, r in fc.get("configs", {}).items():
            if not r.get("names_equal"):
                return "FAIL", [f"{cfg}: final parameter names/order differ from native"]
            if not r.get("matches_summary"):
                return "FAIL", [f"{cfg}: final state does not match the digest recorded in its summary"]
            notes.append(f"{cfg}: final param l2_rel max {r['param_l2_rel_max']:.6f}, max_abs {r['param_max_abs']:.6f}")
            if r["param_l2_rel_max"] > rules["param_l2_rel_max_per_tensor"]["max"]:
                return "FAIL", [f"{cfg}: final parameter l2_rel {r['param_l2_rel_max']:.6f} above {rules['param_l2_rel_max_per_tensor']['max']}"]
            if r["param_max_abs"] > rules["param_max_abs"]["max"]:
                return "FAIL", [f"{cfg}: final parameter max_abs {r['param_max_abs']:.6f} above {rules['param_max_abs']['max']}"]
        return "PASS", notes

    # fallback: compare the full states directly when they are present.
    finals = {}
    for cfg, path in paths.get("final", {}).items():
        if not os.path.exists(path):
            return "PENDING", [f"{cfg}: missing final state {path}"]
        finals[cfg] = torch.load(path, map_location="cpu", weights_only=False)
    if "native" not in finals:
        return "PENDING", ["no native final state: final-parameter rules cannot be evaluated"]
    ref_names, ref_params = finals["native"]["names"], finals["native"]["params"]
    param_notes = []
    for cfg, st in finals.items():
        if st["names"] != ref_names:
            return "FAIL", [f"{cfg}: final parameter names/order differ from native"]
        worst_rel, worst_abs = 0.0, 0.0
        for a, b in zip(st["params"], ref_params):
            x = a.detach().to(torch.float64).flatten()
            y = b.detach().to(torch.float64).flatten()
            d = x - y
            nx = float(y.norm())
            if nx > 0:
                worst_rel = max(worst_rel, float(d.norm()) / nx)
            worst_abs = max(worst_abs, float(d.abs().max()) if d.numel() else 0.0)
        param_notes.append(f"{cfg}: final param l2_rel max {worst_rel:.6f}, max_abs {worst_abs:.6f}")
        if worst_rel > rules["param_l2_rel_max_per_tensor"]["max"]:
            return "FAIL", [f"{cfg}: final parameter l2_rel {worst_rel:.6f} above {rules['param_l2_rel_max_per_tensor']['max']}"]
        if worst_abs > rules["param_max_abs"]["max"]:
            return "FAIL", [f"{cfg}: final parameter max_abs {worst_abs:.6f} above {rules['param_max_abs']['max']}"]
    notes.extend(param_notes)
    return "PASS", notes


def judge(manifest: dict, base: str) -> dict:
    out = {"manifest": manifest.get("name"), "criteria_signoff": manifest.get("criteria_signoff"), "checks": [], "overall": None}
    verdicts = []
    for chk in manifest["checks"]:
        kind, paths = chk["kind"], chk.get("evidence", {})
        if kind == "fixed":
            for pair, rel in paths.items():
                v, notes = check_fixed(os.path.join(base, rel))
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
        man = {"name": "t", "criteria_signoff": "pending", "checks": [{"id": "fixed", "kind": "fixed", "evidence": {"a_vs_b": "missing.json"}}]}
        json.dump(man, open(f"{d}/m.json", "w"))
        r = judge(man, d)
        expect(r["checks"][0]["verdict"] == "PENDING" and r["exit"] == 3, "missing evidence is PENDING with a non-zero exit, never a pass")
        good = {"errors": [], "batches": [{}], "verdicts": [{"index": 0, "results": {"nonfinite": "PASS"}}], "overall": "PASS", "ref_model_sha16": "x", "tgt_model_sha16": "x", "criteria_version": "v1"}
        json.dump(good, open(f"{d}/g.json", "w")); man["checks"][0]["evidence"] = {"a_vs_b": "g.json"}; man["criteria_signoff"] = "owner-signed-off"
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "PASS" and r["overall"] == "PASS" and r["exit"] == 0, "satisfied frozen rule with sign-off is PASS")
        man["criteria_signoff"] = "pending"; r = judge(man, d); expect(r["overall"] == "PENDING" and r["exit"] == 3, "same evidence without owner sign-off is PENDING")
        bad = dict(good); bad["verdicts"] = [{"index": 0, "results": {"nonfinite": "FAIL"}}]; json.dump(bad, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "FAIL" and r["exit"] == 1, "a broken frozen rule is FAIL")
        mis = dict(good); mis["errors"] = ["input fingerprints differ"]; json.dump(mis, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "FAIL", "misaligned inputs are FAIL")
        obs = dict(good); del obs["verdicts"]; json.dump(obs, open(f"{d}/g.json", "w"))
        r = judge(man, d); expect(r["checks"][0]["verdict"] == "FAIL", "observation without criteria is not a pass")
        rep = {"failures": ["stock replay differs"], "cases": {"real_sequence": []}}; json.dump(rep, open(f"{d}/r.json", "w"))
        man2 = {"name": "t2", "criteria_signoff": "owner-signed-off", "checks": [{"id": "replay", "kind": "replay", "evidence": {"replay": "r.json"}}]}
        expect(judge(man2, d)["checks"][0]["verdict"] == "FAIL", "unfaithful replay is FAIL")
        man3 = {"name": "t3", "criteria_signoff": "owner-signed-off", "checks": [{"id": "b", "kind": "blocked", "evidence": {"record": "none.json"}}]}
        expect(judge(man3, d)["overall"] == "FAIL", "a blocked check without its record is FAIL, not BLOCKED")
        json.dump({"blocker": "F-P800-1"}, open(f"{d}/none.json", "w"))
        expect(judge(man3, d)["overall"] == "BLOCKED" and judge(man3, d)["exit"] == 3, "a recorded blocker is BLOCKED with a non-zero exit")
        # trajectory: compact final-state record, bound to the per-step digests, is accepted
        run = {"failures": 0, "input_fingerprint_all_consumed_sha16": "fp", "initial_param_sha16": "init",
               "optimizer_impl": {"fused": False}, "consumed_micro_batches_count": 8,
               "steps_record": [{"step_loss_mean": 1.0, "param_sha_16": "p0", "grad_sha_16": "g0"},
                                {"step_loss_mean": 0.99, "param_sha_16": "p1", "grad_sha_16": "g1"}]}
        json.dump(run, open(f"{d}/native.json", "w")); json.dump(run, open(f"{d}/gemm.json", "w")); json.dump(run, open(f"{d}/native_r2.json", "w"))
        fc = {"native_matches_summary": True, "configs": {"gemm": {"names_equal": True, "matches_summary": True,
              "param_l2_rel_max": 1e-6, "param_max_abs": 1e-7}}}
        json.dump(fc, open(f"{d}/fc.json", "w"))
        man4 = {"name": "t4", "criteria_signoff": "owner-signed-off", "checks": [{"id": "traj", "kind": "trajectory",
                "rules": {"loss_rel_max_per_step": {"max": 0.05}, "param_l2_rel_max_per_tensor": {"max": 0.01},
                          "param_max_abs": {"max": 0.01}},
                "evidence": {"runs": {"native": "native.json", "native_r2": "native_r2.json", "gemm": "gemm.json"}, "final_compare": "fc.json"}}]}
        expect(judge(man4, d)["checks"][0]["verdict"] == "PASS", "compact final-state record with matching digests is PASS")
        man4["checks"][0]["evidence"]["runs"].pop("native_r2")
        expect(judge(man4, d)["checks"][0]["verdict"] == "PENDING", "trajectory without a native rerun is PENDING, not PASS")
        man4["checks"][0]["evidence"]["runs"]["native_r2"] = "native_r2.json"
        fc["configs"]["gemm"]["matches_summary"] = False; json.dump(fc, open(f"{d}/fc.json", "w"))
        expect(judge(man4, d)["checks"][0]["verdict"] == "FAIL", "final-state record not bound to the trajectory is FAIL")
    print("selftest", "OK" if ok else "FAILED"); return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

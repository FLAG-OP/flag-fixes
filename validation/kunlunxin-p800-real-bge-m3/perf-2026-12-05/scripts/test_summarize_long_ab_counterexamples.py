#!/usr/bin/env python3
"""Offline positive/negative regression for summarize_long_ab.py validation.

Uses the archived six-run stats/plan (no P800 run).  Four cases:
  baseline -> rc=0, 3 pairs kept, -1.89% reproduced
  mutated input fingerprint -> rc!=0, names run/pair
  switches_ok=False -> rc!=0, names run/switch
  full_wall rc=1 -> rc!=0, names run/pair
Invalid reports must not contain an aggregate/primary performance result.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import unittest.mock as mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_long_ab as S  # noqa: E402


def pairs_improve(pairs):
    """Strict per-pair gate (review round-5 P3): every pair must carry on/off
    sums and the on arm must be faster. Missing fields or any non-improving
    pair raises AssertionError (the caller turns that into a test failure)."""
    for pname, p in pairs.items():
        on = (p.get("on") or {}).get("sum_ms")
        off = (p.get("off") or {}).get("sum_ms")
        if on is None or off is None:
            raise AssertionError(f"{pname}: missing on/off sum_ms (on={on!r}, off={off!r})")
        if not on < off:
            raise AssertionError(f"{pname}: on_sum_ms {on} is not faster than off_sum_ms {off}")
    return True


def find_archive():
    candidates = [
        os.path.join(HERE, "results-clean", "strict-safe-host-ab-v3-2026-12-16"),
        os.path.join(HERE, "..", "results", "strict-safe-host-2026-12-16", "long_ab_v3"),
    ]
    for root in candidates:
        summary = os.path.join(root, "summary.json")
        if os.path.exists(summary):
            if root.endswith("long_ab_v3"):
                logdir = os.path.join(HERE, "..", "logs", "strict-safe-host-2026-12-16", "long-ab-v3")
            else:
                logdir = os.path.join(HERE, "logs-clean", "strict-safe-host-ab-v3-2026-12-16")
            plan = os.path.join(root, "long_ab_plan.json")
            if os.path.exists(plan):
                return summary, plan, logdir
    raise SystemExit("cannot locate archived long_ab_v3 summary/plan")


def main() -> int:
    summary_path, plan_path, logdir = find_archive()
    archive = json.load(open(summary_path))
    plan = json.load(open(plan_path))
    base_recs = {}
    for name, rec in archive["runs"].items():
        r = copy.deepcopy(rec)
        # mimic run_stats output: full_wall is supplied separately by main
        r.pop("full_wall", None)
        r.pop("full_wall_s", None)
        base_recs[name] = r
    base_fw = {name: copy.deepcopy(rec["full_wall"]) for name, rec in archive["runs"].items()}
    ok = True

    def run_case(name, mutate_recs=None, mutate_fw=None, expect_rc=0, must_contain=None, expect_valid=True):
        nonlocal ok
        recs = copy.deepcopy(base_recs)
        fw = copy.deepcopy(base_fw)
        if mutate_recs:
            mutate_recs(recs)
        if mutate_fw:
            mutate_fw(fw)
        with tempfile.TemporaryDirectory() as tmp:
            json.dump(plan, open(os.path.join(tmp, "long_ab_plan.json"), "w"), indent=1)
            with open(os.path.join(tmp, "full_wall.jsonl"), "w") as f:
                for n in S.run_names("v3"):
                    d = dict(fw[n])
                    # logdir-like key serialized as full_run_info in archive? keep full_wall record
                    f.write(json.dumps(d) + "\n")
            out = os.path.join(tmp, "summary_out.json")
            buf = io.StringIO()
            with mock.patch.object(S, "run_stats", side_effect=lambda n, root, ld: copy.deepcopy(recs[n])):
                with contextlib.redirect_stdout(buf):
                    rc = S.main(["--root", tmp, "--logdir", logdir, "--out", out, "--prefix", "v3"])
            data = json.load(open(out)) if os.path.exists(out) else None
            good = rc == expect_rc
            if data is not None:
                good = good and (data.get("valid") is expect_valid)
                if not expect_valid:
                    good = good and ("aggregate" not in data) and ("pairs" not in data)
            if expect_valid:
                agg = (data or {}).get("aggregate", {})
                good = good and len((data or {}).get("pairs", {})) == 3
                good = good and agg.get("on_minus_off_sum_pct") == -1.89
                good = good and agg.get("off_window_sum_ms") == 423629.5
                good = good and agg.get("on_window_sum_ms") == 415634.1
            failures = (data or {}).get("failures", [])
            if must_contain:
                for needle, target in must_contain.items():
                    if target == "failures":
                        good = good and any(needle in f for f in failures)
                    elif target == "affected_pairs":
                        good = good and needle in (data or {}).get("affected_pairs", [])
                    elif target == "affected_runs":
                        good = good and needle in (data or {}).get("affected_runs", [])
            ok &= good
            print(f"  {'ok  ' if good else 'FAIL'} {name:<48} rc={rc} valid={None if data is None else data.get('valid')} "
                  f"pairs={len((data or {}).get('pairs', {}))} failures={failures[:2]}")
        return data

    run_case("normal archive reproduces -1.89%, 3 pairs", expect_rc=0, expect_valid=True)

    def mut_fp(recs):
        recs["v3_on_p1"]["input_fingerprint"]["all_steps_sha16"] = "0000000000000000"
    run_case(
        "mutated input_fingerprint.all_steps_sha16",
        mutate_recs=mut_fp, expect_rc=1, expect_valid=False,
        must_contain={
            "input fingerprint all_steps_sha16 mismatch": "failures",
            "v3_on_p1": "failures",
            "pair1": "affected_pairs",
        },
    )

    def mut_sw(recs):
        recs["v3_on_p1"]["switches_ok"] = False
    run_case(
        "switches_ok=False for v3_on_p1",
        mutate_recs=mut_sw, expect_rc=1, expect_valid=False,
        must_contain={
            "v3_on_p1": "failures",
            "switch validation failed": "failures",
            "FLAGSCALE_PINNED_H2D": "failures",
            "pair1": "affected_pairs",
        },
    )

    def mut_rc_file(fw):
        fw["v3_on_p1"]["rc"] = 1
    run_case(
        "full_wall.jsonl rc=1 for v3_on_p1",
        mutate_fw=mut_rc_file, expect_rc=1, expect_valid=False,
        must_contain={
            "v3_on_p1": "failures",
            "full_wall rc=1": "failures",
            "pair1": "affected_pairs",
        },
    )

    # ---- v4 (isolated retest): full in-process evidence validation ----
    v4_summary_path = os.path.join(HERE, "..", "results", "strict-safe-host-2026-12-17",
                                   "long_ab_v4_isolated", "summary.json")
    v4_dir = os.path.dirname(v4_summary_path)
    if os.path.exists(v4_summary_path):
        v4_archive = json.load(open(v4_summary_path))
        v4_plan = v4_archive.get("plan")
        v4_recs = {}
        v4_fw = {}
        for name, rec in v4_archive["runs"].items():
            r = copy.deepcopy(rec)
            fw = r.pop("full_wall", None)
            r.pop("full_wall_s", None)
            v4_recs[name] = r
            v4_fw[name] = copy.deepcopy(fw) if isinstance(fw, dict) else {
                "name": name, "rc": 0, "wall_s": r.get("full_wall_s")}

        shared_out = os.path.join(v4_dir, "_regression_summary_out.json")
        if os.path.exists(shared_out):
            os.remove(shared_out)  # no stale report may survive into this regression

        def v4_case(name, mutate_recs=None, expect_rc=0, expect_valid=True, must_contain=None):
            nonlocal ok
            recs = copy.deepcopy(v4_recs)
            fw = copy.deepcopy(v4_fw)
            if mutate_recs:
                mutate_recs(recs)
            with tempfile.TemporaryDirectory() as tmp:
                json.dump(v4_plan, open(os.path.join(tmp, "long_ab_plan.json"), "w"), indent=1)
                with open(os.path.join(tmp, "full_wall.jsonl"), "w") as f:
                    for n in S.run_names("v4"):
                        f.write(json.dumps(dict(fw[n])) + "\n")
                # reuse the SAME --out across cases: a failing later run must
                # REPLACE the previous report at this path — a stale valid
                # report left behind is itself a failure (review round-5 P2)
                out = shared_out
                stale = json.load(open(out)) if os.path.exists(out) else None
                buf = io.StringIO()
                with mock.patch.object(S, "run_stats", side_effect=lambda n, root, ld: copy.deepcopy(recs[n])):
                    with contextlib.redirect_stdout(buf):
                        rc = S.main(["--root", tmp, "--logdir", os.path.dirname(tmp), "--out", out,
                                     "--prefix", "v4", "--require-inproc"])
                data = json.load(open(out)) if os.path.exists(out) else None
                if not expect_valid and stale is not None and stale.get("valid"):
                    # the previous report must have been overwritten
                    if data is None or data.get("valid") is not False or "aggregate" in (data or {}):
                        good = False
                        print(f"      STALE REPORT LEFT: previous valid=true survived at {out}")
                good = rc == expect_rc
                if data is not None:
                    good = good and (data.get("valid") is expect_valid)
                    if not expect_valid:
                        good = good and ("aggregate" not in data) and ("pairs" not in data)
                if expect_valid:
                    agg = (data or {}).get("aggregate", {})
                    pairs = (data or {}).get("pairs", {})
                    good = good and len(pairs) == 3
                    good = good and agg.get("on_faster_steps") == 150
                    good = good and agg.get("on_minus_off_sum_pct") == -1.95
                    good = good and agg.get("off_window_sum_ms") == 412973.2
                    good = good and agg.get("on_window_sum_ms") == 404927.6
                    if pairs:
                        try:
                            good = good and pairs_improve(pairs)
                        except AssertionError as perr:
                            good = False
                            print(f"      per-pair assertion failed: {perr}")
                failures = (data or {}).get("failures", [])
                if must_contain:
                    for needle, target in must_contain.items():
                        if target == "failures":
                            good = good and any(needle in f for f in failures)
                        elif target == "affected_pairs":
                            good = good and needle in (data or {}).get("affected_pairs", [])
                        elif target == "affected_runs":
                            good = good and needle in (data or {}).get("affected_runs", [])
                ok &= good
                print(f"  {'ok  ' if good else 'FAIL'} [v4] {name:<44} rc={rc} valid={None if data is None else data.get('valid')} "
                      f"pairs={len((data or {}).get('pairs', {}))} failures={failures[:2]}")

        v4_case("v4 normal reproduces -1.95%, 150/150, 3 pairs", expect_rc=0, expect_valid=True)

        def mut_v4_feat_tail(recs):
            st = recs["v4_on_p1"]["inproc_evidence"]["steps"]["1"]
            st["feature_digests"] = st["feature_digests"][:-1]  # 20 -> 19, counts/sha unchanged
        v4_case(
            "v4_on_p1 step1 truncated feature_digests",
            mutate_recs=mut_v4_feat_tail, expect_rc=1, expect_valid=False,
            must_contain={
                "v4_on_p1 in-process step 1": "failures",
                "in-process step 1 feature_digests must have 20 entries": "failures",
                "pair1": "affected_pairs",
            },
        )

        def mut_v4_drop_all_hashes(recs):
            for run in recs.values():
                ip = run.get("inproc_evidence")
                if isinstance(ip, dict):
                    ip.pop("step_hashes", None)
                    ip.pop("all_steps_sha16", None)
        v4_case(
            "v4 all runs drop in-process step_hashes/all_steps",
            mutate_recs=mut_v4_drop_all_hashes, expect_rc=1, expect_valid=False,
            must_contain={
                "in-process step_hashes missing/invalid": "failures",
                "in-process all_steps_sha16 missing/untested": "failures",
            },
        )

        def mut_v4_drop_step_hashes_only(recs):
            # delete ONLY step_hashes, keep all_steps_sha16 — the previous
            # implementation crashed with AttributeError here and left the
            # previous valid report in place (review round-5 P2 case 1)
            recs["v4_on_p1"]["inproc_evidence"].pop("step_hashes", None)
        v4_case(
            "v4_on_p1 step_hashes deleted, all_steps kept",
            mutate_recs=mut_v4_drop_step_hashes_only, expect_rc=1, expect_valid=False,
            must_contain={
                "v4_on_p1 in-process step_hashes missing/invalid": "failures",
                "v4_on_p1": "affected_runs",
                "pair1": "affected_pairs",
            },
        )

        def mut_v4_step1_null(recs):
            # steps["1"] = null — the previous implementation crashed with
            # AttributeError on this too (review round-5 P2 case 2)
            recs["v4_on_p1"]["inproc_evidence"]["steps"]["1"] = None
        v4_case(
            "v4_on_p1 steps['1'] set to null",
            mutate_recs=mut_v4_step1_null, expect_rc=1, expect_valid=False,
            must_contain={
                "v4_on_p1 in-process step 1 evidence is not an object": "failures",
                "v4_on_p1": "affected_runs",
                "pair1": "affected_pairs",
            },
        )

        # per-pair assertion self-test: an equal pair must fail the strict gate
        try:
            pairs_improve({"pair1": {"on": {"sum_ms": 100}, "off": {"sum_ms": 100}}})
            print("  FAIL per-pair assertion accepted an equal pair")
            ok = False
        except AssertionError:
            print("  ok   per-pair assertion rejects an equal pair")
    else:
        print("  SKIP v4 checks: archive not found at", v4_summary_path)

    print("summarize_long_ab counterexamples", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

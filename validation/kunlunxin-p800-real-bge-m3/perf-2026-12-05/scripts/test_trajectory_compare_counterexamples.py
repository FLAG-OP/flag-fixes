#!/usr/bin/env python3
"""Offline negative regression for trajectory_candidate_compare.py / compare_three_seeds.py."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def digest(t):
    if t is None:
        return "none"
    h = hashlib.sha256()
    h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def param_digest(params):
    return hashlib.sha256(b"".join(bytes.fromhex(digest(p)) for p in params)).hexdigest()[:16]


def make_payload(seed: int, base_param: torch.Tensor):
    params = [base_param.clone(), base_param.clone()]
    return {
        "names": ["w", "pooler_unused"],
        "params": params,
        "grads": [torch.ones_like(base_param), None],
        "optimizer_state": {
            "w": {
                "step": torch.tensor(1.0),
                "exp_avg": torch.zeros_like(base_param, dtype=torch.float32),
                "exp_avg_sq": torch.zeros_like(base_param, dtype=torch.float32),
            }
        },
        "meta": {"label": "seed", "steps": 6, "seed": seed},
    }


def make_summary(label: str, payload, seed: int, candidate: bool):
    losses = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    steps = []
    for i, loss in enumerate(losses):
        rec = {
            "step": i, "step_loss_mean": loss, "lr": 1e-7,
            "grad_nonfinite": 0, "params_nonfinite": 0,
            "optimizer_state_nonfinite": 0, "loss_nonfinite": 0,
        }
        if candidate:
            rec["diagnostics"] = {"loss": True, "gradients": True, "params": True, "optimizer_state": True}
            rec["first_anomaly"] = None
        if i == len(losses) - 1:
            rec["param_sha_16"] = param_digest(payload["params"])
        steps.append(rec)
    return {
        "label": label, "seed": seed, "steps": len(losses), "batch_rows": 2, "accum": 1,
        "input_fingerprint_all_consumed_sha16": "synthetic-fp",
        "initial_param_sha16": "synthetic-init", "failures": 0,
        "diagnostics_enabled": True if candidate else None,
        "first_anomaly": None, "optimizer_impl": {"type": "AdamW", "fused": False},
        "steps_record": steps,
    }


def write_pair(case_dir: str, seed: int, base_param: torch.Tensor):
    native_payload = make_payload(seed, base_param)
    cand_payload = make_payload(seed, base_param)
    for label, payload, summary in (
        ("native", native_payload, make_summary("native", native_payload, seed, candidate=False)),
        ("candidate", cand_payload, make_summary("candidate", cand_payload, seed, candidate=True)),
    ):
        d = os.path.join(case_dir, label)
        os.makedirs(d, exist_ok=True)
        torch.save(payload, os.path.join(d, "final.pt"))
        json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1)


def load_case(case_dir: str):
    pl = torch.load(os.path.join(case_dir, "candidate", "final.pt"), map_location="cpu", weights_only=False)
    sm = json.load(open(os.path.join(case_dir, "candidate", "summary.json")))
    return pl, sm


def save_case(case_dir: str, pl, sm):
    torch.save(pl, os.path.join(case_dir, "candidate", "final.pt"))
    json.dump(sm, open(os.path.join(case_dir, "candidate", "summary.json"), "w"), indent=1)


def run_compare(case_dir: str, out: str):
    cmd = [sys.executable, os.path.join(HERE, "trajectory_candidate_compare.py"),
           "--trajectory", case_dir, "--reference", "native", "--candidate", "candidate",
           "--criteria", os.path.join(HERE, "criteria_trajectory_v1.json"),
           "--expect-fused", "false", "--out", out]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    data = json.load(open(out)) if os.path.exists(out) else None
    return proc.returncode, data


def main() -> int:
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        seed = 42
        base_param = torch.ones(2, dtype=torch.bfloat16)
        clean = os.path.join(tmp, "clean")
        write_pair(clean, seed, base_param)
        out = os.path.join(tmp, "compare.json")

        def check(name, expect_pass, must_contain=None):
            nonlocal ok
            rc, data = run_compare(clean, out)
            verdict = data.get("verdict") if isinstance(data, dict) else None
            failures = list((data or {}).get("failures", []))
            good = (rc == 0 and verdict == "PASS") if expect_pass else (rc != 0 and verdict == "FAIL")
            if must_contain is not None:
                good = good and any(any(s in f for s in must_contain) for f in failures)
            ok &= good
            print(f"  {'ok  ' if good else 'FAIL'} {name:<48} rc={rc} verdict={verdict} "
                  f"failures={failures[:2]}", flush=True)
            return failures

        check("baseline synthetic checkpoint", True)

        def mutate(name, mutator, must_contain):
            work = os.path.join(tmp, "work")
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(clean, work)
            pl, sm = load_case(work)
            mutator(pl, sm)
            save_case(work, pl, sm)
            for label in ("native",):
                pass
            # point comparator at work
            cmd = [sys.executable, os.path.join(HERE, "trajectory_candidate_compare.py"),
                   "--trajectory", work, "--reference", "native", "--candidate", "candidate",
                   "--criteria", os.path.join(HERE, "criteria_trajectory_v1.json"),
                   "--expect-fused", "false", "--out", out]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            data = json.load(open(out)) if os.path.exists(out) else None
            verdict = data.get("verdict") if isinstance(data, dict) else None
            failures = list((data or {}).get("failures", []))
            good = proc.returncode != 0 and verdict == "FAIL" and any(
                any(s in f for s in must_contain) for f in failures
            )
            nonlocal ok
            ok &= good
            print(f"  {'ok  ' if good else 'FAIL'} {name:<48} rc={proc.returncode} verdict={verdict} "
                  f"failures={failures[:2]}", flush=True)

        def mut_param_nan(pl, sm):
            pl["params"][0][0] = float("nan")
            sm["steps_record"][-1]["param_sha_16"] = param_digest(pl["params"])

        def mut_grad_nan(pl, sm):
            pl["grads"][0][0] = float("nan")

        def mut_state_inf(pl, sm):
            pl["optimizer_state"]["w"]["exp_avg"][0] = float("inf")

        def mut_step_grad_nf(pl, sm):
            sm["steps_record"][5]["grad_nonfinite"] = 1

        def mut_missing_diag(pl, sm):
            sm["steps_record"][2].pop("diagnostics")

        def mut_missing_field(pl, sm):
            sm["steps_record"][3].pop("optimizer_state_nonfinite")

        def mut_missing_step(pl, sm):
            sm["steps_record"] = sm["steps_record"][:-1]

        mutate("final parameter NaN", mut_param_nan, ["non-finite final parameter"])
        mutate("candidate final grads[0] NaN", mut_grad_nan, ["candidate final grad non-finite"])
        mutate("candidate optimizer_state exp_avg Inf", mut_state_inf, ["candidate final optimizer_state non-finite"])
        mutate("step 5 grad_nonfinite=1", mut_step_grad_nf, ["step 5 grad_nonfinite=1"])
        mutate("step 2 diagnostics missing/untested", mut_missing_diag, ["diagnostics missing/untested"])
        mutate("step 3 optimizer_state_nonfinite missing", mut_missing_field, ["optimizer_state_nonfinite missing/untested"])
        mutate("missing final step", mut_missing_step, ["steps_record length differs", "missing/duplicate steps"])

        # three-seed aggregation exit propagation
        base = os.path.join(tmp, "three")
        for sd in (42, 43, 44):
            write_pair(os.path.join(base, f"s{sd}"), sd, base_param)
        out3 = os.path.join(tmp, "three.json")
        label = f"counterexample-{os.getpid()}"
        cmd = [sys.executable, os.path.join(HERE, "compare_three_seeds.py"),
               "--label", label, "--out", out3, "--expect-fused", "false"]
        for sd in (42, 43, 44):
            cmd += [f"--seed{sd}-candidate", os.path.join(base, f"s{sd}", "candidate"),
                    f"--seed{sd}-native", os.path.join(base, f"s{sd}", "native")]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        d3 = json.load(open(out3)) if os.path.exists(out3) else {}
        good = proc.returncode == 0 and d3.get("overall") == "PASS"
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {'three-seed baseline':<48} rc={proc.returncode} overall={d3.get('overall')}")
        sm = json.load(open(os.path.join(base, "s43", "candidate", "summary.json")))
        sm["steps_record"][1]["grad_nonfinite"] = 1
        json.dump(sm, open(os.path.join(base, "s43", "candidate", "summary.json"), "w"), indent=1)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        d3 = json.load(open(out3)) if os.path.exists(out3) else {}
        bad_seed = d3.get("seeds", {}).get("43", {}).get("verdict")
        good = proc.returncode != 0 and d3.get("overall") == "FAIL" and bad_seed == "FAIL"
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {'three-seed failing seed propagates exit code':<48} "
              f"rc={proc.returncode} overall={d3.get('overall')} seed43={bad_seed}")

    print("trajectory compare counterexamples", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

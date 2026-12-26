#!/usr/bin/env python3
"""Offline positive/negative regression for trajectory_candidate_compare.py / compare_three_seeds.py."""
from __future__ import annotations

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


def payload_check_counts(payload):
    grad_checked = sum(1 for g in payload.get("grads", []) if g is not None)
    param_checked = len(payload.get("params", []))
    state_checked = sum(
        1
        for entry in payload.get("optimizer_state", {}).values()
        if isinstance(entry, dict)
        for value in entry.values()
        if torch.is_tensor(value)
    )
    return grad_checked, param_checked, state_checked


def make_summary(label: str, payload, seed: int, candidate: bool):
    losses = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    grad_checked, param_checked, state_checked = payload_check_counts(payload)
    expected_no_grad = [n for n, g in zip(payload["names"], payload["grads"]) if g is None]
    steps = []
    for i, loss in enumerate(losses):
        rec = {
            "step": i, "step_loss_mean": loss, "lr": 1e-7,
            "grad_nonfinite": 0, "params_nonfinite": 0,
            "optimizer_state_nonfinite": 0, "loss_nonfinite": 0,
            "optimizer_state_items": state_checked,
        }
        if candidate:
            rec["diagnostics"] = {"loss": True, "gradients": True, "params": True, "optimizer_state": True}
            rec["first_anomaly"] = None
            rec["grad_tensors_checked"] = grad_checked
            rec["params_tensors_checked"] = param_checked
            rec["optimizer_state_tensors_checked"] = state_checked
            rec["expected_no_grad_params"] = list(expected_no_grad)
        if i == len(losses) - 1:
            rec["param_sha_16"] = param_digest(payload["params"])
        steps.append(rec)
    summary = {
        "label": label, "seed": seed, "steps": len(losses), "batch_rows": 2, "accum": 1,
        "input_fingerprint_all_consumed_sha16": "synthetic-fp",
        "initial_param_sha16": "synthetic-init", "failures": 0,
        "diagnostics_enabled": True if candidate else None,
        "first_anomaly": None, "optimizer_impl": {"type": "AdamW", "fused": False},
        "steps_record": steps,
    }
    if candidate:
        summary["expected_no_grad_params"] = list(expected_no_grad)
    return summary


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

        rc, data = run_compare(clean, out)
        verdict = data.get("verdict") if isinstance(data, dict) else None
        failures = list((data or {}).get("failures", []))
        good = rc == 0 and verdict == "PASS" and not failures
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {'baseline synthetic checkpoint':<48} "
              f"rc={rc} verdict={verdict} failures={failures[:2]}", flush=True)

        def mutate(name, side, mutator, expected):
            nonlocal ok
            work = os.path.join(tmp, "work")
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(clean, work)
            if side == "candidate":
                payload = torch.load(os.path.join(work, "candidate", "final.pt"),
                                     map_location="cpu", weights_only=False)
                sm = json.load(open(os.path.join(work, "candidate", "summary.json")))
                mutator(payload, sm)
                torch.save(payload, os.path.join(work, "candidate", "final.pt"))
                json.dump(sm, open(os.path.join(work, "candidate", "summary.json"), "w"), indent=1)
            else:
                final_path = os.path.join(work, "native", "final.pt")
                payload = torch.load(final_path, map_location="cpu", weights_only=False)
                mutator(payload, None)
                torch.save(payload, final_path)
            rc, data = run_compare(work, out)
            verdict = data.get("verdict") if isinstance(data, dict) else None
            failures = list((data or {}).get("failures", []))
            missing = [s for s in expected if not any(s in f for f in failures)]
            good = rc != 0 and verdict == "FAIL" and not missing
            ok &= good
            print(f"  {'ok  ' if good else 'FAIL'} {name:<48} rc={rc} verdict={verdict} "
                  f"failures={failures[:2]}", flush=True)
            if missing:
                print(f"       missing failure reasons: {missing}", flush=True)

        def mut_param_nan(pl, sm):
            pl["params"][0][0] = float("nan")
            sm["steps_record"][-1]["param_sha_16"] = param_digest(pl["params"])

        def mut_grad_nan(pl, sm):
            pl["grads"][0][0] = float("nan")

        def mut_grad_scalar(pl, sm):
            pl["grads"][0] = float("nan")

        def mut_state_inf(pl, sm):
            pl["optimizer_state"]["w"]["exp_avg"][0] = float("inf")

        def mut_state_none(pl, sm):
            pl["optimizer_state"]["w"]["exp_avg"] = None

        def mut_state_dtype(pl, sm):
            pl["optimizer_state"]["w"]["exp_avg"] = pl["optimizer_state"]["w"]["exp_avg"].to(torch.float16)

        def mut_zero_counts(pl, sm):
            for rec in sm["steps_record"]:
                rec["grad_tensors_checked"] = 0
                rec["params_tensors_checked"] = 0
                rec["optimizer_state_tensors_checked"] = 0

        def mut_step_grad_nf(pl, sm):
            sm["steps_record"][5]["grad_nonfinite"] = 1

        def mut_missing_diag(pl, sm):
            sm["steps_record"][2].pop("diagnostics")

        def mut_missing_field(pl, sm):
            sm["steps_record"][3].pop("optimizer_state_nonfinite")

        def mut_missing_step(pl, sm):
            sm["steps_record"] = sm["steps_record"][:-1]

        def mut_ref_grad_nan(pl, sm):
            pl["grads"][0][0] = float("nan")

        def mut_ref_state_nan(pl, sm):
            pl["optimizer_state"]["w"]["exp_avg"][0] = float("nan")

        mutate("final parameter NaN", "candidate", mut_param_nan,
               ["non-finite final parameter"])
        mutate("candidate final grads[0] NaN", "candidate", mut_grad_nan,
               ["candidate final grad non-finite in w"])
        mutate("candidate grads[0] scalar NaN type", "candidate", mut_grad_scalar,
               ["candidate final grad w has invalid type float"])
        mutate("candidate optimizer_state exp_avg Inf", "candidate", mut_state_inf,
               ["candidate final optimizer_state non-finite in w.exp_avg"])
        mutate("candidate optimizer_state exp_avg None", "candidate", mut_state_none,
               ["candidate final optimizer_state w.exp_avg has invalid type NoneType"])
        mutate("candidate optimizer_state exp_avg FP16 dtype", "candidate", mut_state_dtype,
               ["candidate/ref final optimizer_state dtype differs for w.exp_avg",
                "torch.float16", "torch.float32"])
        mutate("candidate all three checked counts 0", "candidate", mut_zero_counts,
               ["candidate step 0 grad_tensors_checked=0",
                "candidate step 0 params_tensors_checked=0",
                "candidate step 0 optimizer_state_tensors_checked=0"])
        mutate("step 5 grad_nonfinite=1", "candidate", mut_step_grad_nf,
               ["candidate step 5 grad_nonfinite=1"])
        mutate("step 2 diagnostics missing/untested", "candidate", mut_missing_diag,
               ["candidate step 2 diagnostics missing/untested"])
        mutate("step 3 optimizer_state_nonfinite missing", "candidate", mut_missing_field,
               ["candidate step 3 optimizer_state_nonfinite missing/untested"])
        mutate("missing final step", "candidate", mut_missing_step,
               ["candidate steps_record length differs from steps"])
        mutate("reference final grads[0] NaN", "reference", mut_ref_grad_nan,
               ["reference final grad non-finite in w"])
        mutate("reference optimizer_state exp_avg NaN", "reference", mut_ref_state_nan,
               ["reference final optimizer_state non-finite in w.exp_avg"])

        # three-seed aggregation exit propagation + portable persistent outputs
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
        cmp_paths = [d3.get("seeds", {}).get(str(sd), {}).get("compare") for sd in (42, 43, 44)]
        persistent_ok = all(p and os.path.exists(p) and os.path.abspath(p).startswith(os.path.abspath(tmp))
                            and not os.path.abspath(p).startswith("/tmp/opencode") for p in cmp_paths)
        good = proc.returncode == 0 and d3.get("overall") == "PASS" and persistent_ok
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {'three-seed baseline':<48} rc={proc.returncode} "
              f"overall={d3.get('overall')} persistent={persistent_ok}")
        if not good:
            print(f"       stderr={proc.stderr[-500:]!r} compare_paths={cmp_paths}", flush=True)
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

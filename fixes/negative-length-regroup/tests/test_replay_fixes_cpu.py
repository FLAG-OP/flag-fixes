#!/usr/bin/env python3
"""CPU checks for the round-70 replay-script fixes.

Covers, without real weights or a device:
1. AdamW snapshot restore: the old shared-snapshot path mutates ``step``
   across arms (review finding), the per-arm deep-copy path does not.
2. ``verify_capture_structure`` accepts independent per-micro records and
   rejects the aliased-record pattern from round 69 (720 duplicated rows).
3. ``worst_logit_columns`` labels the changed columns by (query, slot).
4. ``verdict_for`` bounds behave as documented.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

FIX = Path(__file__).resolve().parent
sys.path.insert(0, str(FIX))

import replay_original_step4_numeric as replay


def check_adamw_restore() -> bool:
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def step_once():
        optimizer.zero_grad(set_to_none=True)
        loss = sum(p.sum() for p in model.parameters())
        loss.backward()
        optimizer.step()

    for _ in range(4):
        step_once()
    snapshot = replay.state_to_cpu(optimizer.state_dict())

    # Old pattern: the same CPU snapshot dict is loaded by every arm.
    # Use a sacrificial copy so the shared-mutation bug cannot corrupt the
    # pristine snapshot before the new-pattern check below.
    snapshot_pristine = copy.deepcopy(snapshot)
    model_old = copy.deepcopy(model)
    optimizer_old = torch.optim.AdamW(model_old.parameters(), lr=1e-3)
    steps_seen = []
    for _ in range(3):
        optimizer_old.load_state_dict(snapshot_pristine)
        step_value = optimizer_old.state[model_old[0].weight]["step"]
        steps_seen.append(float(step_value.item()))
        step_once_old = sum(p.sum() for p in model_old.parameters())
        optimizer_old.zero_grad(set_to_none=True)
        step_once_old.backward()
        optimizer_old.step()
    old_mutated = steps_seen != [4.0, 4.0, 4.0]

    # New pattern: an independent deep copy per arm, model restored too.
    model_new_template = copy.deepcopy(model)
    updates = []
    steps_new = []
    for _ in range(3):
        model_new = copy.deepcopy(model_new_template)
        optimizer_new = torch.optim.AdamW(model_new.parameters(), lr=1e-3)
        optimizer_new.load_state_dict(copy.deepcopy(snapshot))
        signature = replay.optimizer_state_signature(optimizer_new)
        steps_new.append(signature["step_values"])
        delta_before = {
            name: parameter.detach().clone()
            for name, parameter in model_new.named_parameters()
        }
        loss = sum(p.sum() for p in model_new.parameters())
        optimizer_new.zero_grad(set_to_none=True)
        loss.backward()
        optimizer_new.step()
        updates.append(
            replay.sha256_state(
                {
                    name: parameter.detach().cpu() - delta_before[name].cpu()
                    for name, parameter in model_new.named_parameters()
                }
            )
        )
    new_ok = all(steps == [4.0] for steps in steps_new) and len(set(updates)) == 1
    print(f"adamw restore: old path mutated steps = {old_mutated} "
          f"(steps seen {steps_seen}); new path steps {steps_new}, "
          f"identical updates = {len(set(updates)) == 1}")
    return old_mutated and new_ok


def fake_records():
    """Two independent micro records, 3 queries x 2 slots, one CE each."""

    records = []
    for micro in range(2):
        calls = []
        for call_index in range(4):
            calls.append(
                {
                    "row_signatures": [
                        {
                            "query": query,
                            "full_width": 8,
                            "valid_tokens": 3,
                            "valid_token_ids_sha256": f"h{call_index}-{query}",
                            "full_attention_mask_sha256": "m",
                            "mask_is_right_padded": True,
                            "padded_positions": 5,
                        }
                        for query in range(3)
                    ]
                }
            )
        records.append(
            {
                "micro": micro,
                "model_calls": calls,
                "cross_entropy": {
                    "logits": torch.zeros(3, 3),
                    "labels": torch.tensor([0, 3, 6][:3]),
                },
            }
        )
    return records


def aliased_records():
    """The round-69 pattern: one dict shared by every micro."""

    shared = {
        "micro": None,
        "model_calls": fake_records()[0]["model_calls"] * 2,
        "cross_entropy": fake_records()[0]["cross_entropy"],
    }
    return [shared for _ in range(2)]


def check_structure() -> bool:
    good = replay.verify_capture_structure(fake_records(), 2, 3, 2)
    bad = replay.verify_capture_structure(aliased_records(), 2, 3, 2)
    print(f"structure: independent records -> {len(good)} violations; "
          f"aliased records -> {len(bad)} violations")
    return not good and bool(bad)


def check_worst_columns() -> bool:
    native = torch.zeros(3, 9)  # 3 queries x (1 positive + 2 slots)
    candidate = native.clone()
    # Column 5 is query 1, slot 1: 5 // 3 = 1, 5 % 3 = 2 -> slot remainder-1.
    candidate[0, 5] = 1.0
    columns = replay.worst_logit_columns(native, candidate, 3, 2)
    worst = columns[0]
    ok = worst["query"] == 1 and worst["negative_slot"] == 1
    print(f"worst columns: {columns}")
    return ok


def check_verdict() -> bool:
    comparison = {"max_abs": 0.01, "relative_l2": 0.001, "reference_max_abs": 1.0}
    calibration = {"max_abs": 0.0, "relative_l2": 0.0}
    verdict = replay.verdict_for(comparison, calibration)
    zero = replay.verdict_for(
        {"max_abs": 0.0, "relative_l2": 0.0, "reference_max_abs": 1.0},
        calibration,
    )
    huge = replay.verdict_for(
        {"max_abs": 1.0, "relative_l2": 0.5, "reference_max_abs": 1.0},
        calibration,
    )
    calibrated = replay.verdict_for(
        {"max_abs": 0.05, "relative_l2": 0.02, "reference_max_abs": 1.0},
        {"max_abs": 0.05, "relative_l2": 0.02},
    )
    print(f"verdict: small-vs-zero-calibration pass={verdict['pass']} "
          f"(floor bound {verdict['max_abs_bound']:.4f}); exact-zero "
          f"pass={zero['pass']}; huge pass={huge['pass']}; "
          f"at-calibration pass={calibrated['pass']}")
    return verdict["pass"] and zero["pass"] and not huge["pass"] and calibrated["pass"]


def check_acceptance_exit_code() -> bool:
    """Round-71 check: capture success but AdamW verdict fails -> exit 3.

    The verdict snapshot is the authoritative round-70 real-weights run
    (results/issue13/negative_length_crop_numeric_replay_original_step4_r70.json):
    structure and crop assertions clean, forward bitwise identical, gradient
    items within the bf16 floor, adamw_delta over the strict per-tensor bound,
    post-update parameters within the floor, no non-finite values.
    """

    verdicts = {
        "embedding_rows": {"pass": True},
        "cross_entropy_logits": {"pass": True},
        "pre_clip_gradients": {"pass": True},
        "post_clip_gradients": {"pass": True},
        "adamw_delta": {
            "pass": False,
            "max_abs": 3.0517578125e-05,
            "max_abs_bound": 9.5367431640625e-07,
            "relative_l2": 0.2617872138728997,
            "relative_l2_bound": 0.03125,
        },
        "post_adamw_parameters": {"pass": True},
        "forward_finiteness": {"pass": True},
        "labels_expected": {"pass": True},
    }
    overall = replay.overall_acceptance(verdicts, True, "acceptance")
    exit_acceptance = replay.decide_exit_code([], overall, True)
    exit_diagnostic = replay.decide_exit_code([], overall, False)
    exit_structural = replay.decide_exit_code(["broken"], overall, True)
    passing = {k: {"pass": True} for k in replay.MANDATORY_VERDICT_ITEMS}
    overall_pass = replay.overall_acceptance(passing, True, "acceptance")
    exit_clean = replay.decide_exit_code([], overall_pass, True)
    ok = (
        overall["failed_items"] == ["adamw_delta"]
        and overall["pass"] is False
        and exit_acceptance == 3
        and exit_diagnostic == 0
        and exit_structural == 2
        and exit_clean == 0
    )
    print(
        f"acceptance exit codes: adamw-only failure -> acceptance={exit_acceptance}, "
        f"diagnostic={exit_diagnostic}; structural -> {exit_structural}; "
        f"all-pass -> {exit_clean}"
    )
    return ok


def check_forward_nonfinite_verdict() -> bool:
    """Round-72 check: NaN in a later group must fail the forward verdict.

    Review repro (7334976008): the reference is finite; the first comparison
    group is identical; a later group's candidate holds NaN. The old summary
    counted the non-finite row but `verdict_for` could still return pass.
    Now the summary propagates `nonfinite`, the verdict fails, and the
    acceptance decision fails with exit code 3.
    """

    ref = torch.randn(4, 8)
    first = ref.clone()
    later = ref.clone()
    later[0, 0] = float("nan")
    calib = replay.summarize_row_comparison(
        [
            {"micro": 0, **replay.compare_tensors(ref, ref.clone())},
        ]
    )
    summary = replay.summarize_row_comparison(
        [
            {"micro": 0, **replay.compare_tensors(ref, first)},
            {"micro": 1, **replay.compare_tensors(ref, later)},
        ]
    )
    verdict = replay.verdict_for(summary, calib)
    verdicts = {k: {"pass": True} for k in replay.MANDATORY_VERDICT_ITEMS}
    verdicts["embedding_rows"] = verdict
    overall = replay.overall_acceptance(verdicts, True, "acceptance")
    exit_code = replay.decide_exit_code([], overall, True)
    ok = (
        summary["nonfinite"] is True
        and verdict["nonfinite"] is True
        and verdict["pass"] is False
        and overall["failed_items"] == ["embedding_rows"]
        and overall["pass"] is False
        and exit_code == 3
    )
    print(
        f"forward nonfinite: summary.nonfinite={summary['nonfinite']}, "
        f"verdict pass={verdict['pass']}, failed={overall['failed_items']}, "
        f"exit={exit_code}"
    )
    return ok


def check_labels_misaligned_verdict() -> bool:
    """Round-72 check: finite values with misaligned labels must fail.

    queries=3 with 3 negative slots expects positives at columns 0/4/8.
    Native and native-repeat carry those; the candidate's labels are shifted.
    `labels_acceptance` must fail, the overall decision must name
    `labels_expected`, and acceptance must exit 3. An aligned control passes.
    """

    expected = torch.tensor([0, 4, 8])
    shifted = torch.tensor([1, 5, 9])
    captured = [
        {
            "native": expected,
            "native_repeat": expected,
            "candidate": shifted,
        },
        {
            "native": expected,
            "native_repeat": expected,
            "candidate": expected,
        },
    ]
    verdict = replay.labels_acceptance(captured, 3, 3)
    verdicts = {k: {"pass": True} for k in replay.MANDATORY_VERDICT_ITEMS}
    verdicts["labels_expected"] = verdict
    overall = replay.overall_acceptance(verdicts, True, "acceptance")
    exit_code = replay.decide_exit_code([], overall, True)
    ok = (
        verdict["labels_match_expected_arange"] is False
        and verdict["labels_equal_across_arms"] is False
        and verdict["pass"] is False
        and overall["failed_items"] == ["labels_expected"]
        and exit_code == 3
    )
    aligned = replay.labels_acceptance(
        [
            {
                "native": expected,
                "native_repeat": expected,
                "candidate": expected,
            }
        ],
        3,
        3,
    )
    ok = ok and aligned["pass"] is True
    print(
        f"labels misaligned: pass={verdict['pass']}, "
        f"failed={overall['failed_items']}, exit={exit_code}; "
        f"aligned control pass={aligned['pass']}"
    )
    return ok


def check_bf16_rounding_audit() -> bool:
    """Round-72 check: the fp64 audit reproduces a real AdamW write-back.

    A real single-element torch AdamW (fp32) update is compared against the
    audit's fp64 emulation: the emulated pre-rounding result must round to
    exactly the value torch wrote back. A second arm with a slightly
    different exp_avg then shows the pre-rounding difference and how the two
    write-backs relate.
    """

    p = torch.nn.Parameter(torch.tensor([0.02], dtype=torch.float32))
    optimizer = torch.optim.AdamW([p], lr=2e-5, weight_decay=0.01)
    optimizer.state[p]["exp_avg"] = torch.tensor([1e-4])
    optimizer.state[p]["exp_avg_sq"] = torch.tensor([1e-6])
    optimizer.state[p]["step"] = torch.tensor(4.0)
    grad = torch.tensor([1e-3])
    p.grad = grad.clone()
    before = p.detach().clone()
    optimizer.step()
    after = p.detach().clone()

    inputs = {
        "native": {
            "theta0": before,
            "grad": grad,
            "exp_avg": torch.tensor([1e-4]),
            "exp_avg_sq": torch.tensor([1e-6]),
            "step": 4.0,
            "written": after,
        },
        "candidate": {
            "theta0": before,
            "grad": grad,
            "exp_avg": torch.tensor([1.0000001e-4]),
            "exp_avg_sq": torch.tensor([1e-6]),
            "step": 4.0,
            "written": after,
        },
    }
    hyper = {
        "lr": 2e-5,
        "weight_decay": 0.01,
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-8,
    }
    audit = replay.bf16_rounding_audit(inputs, hyper)
    native_arm = audit["per_arm"]["native"]
    ok = native_arm["writeback_matches_rounded_pre"] is True and (
        native_arm["param_update_written"] == float(after - before)
    )
    print(
        f"bf16 audit: torch fp32 write-back {native_arm['written_param']:.6e} "
        f"reproduced by fp64 emulation: "
        f"{native_arm['writeback_matches_rounded_pre']}; pre-rounding update "
        f"{native_arm['update_pre_rounding_fp64']:.6e}; cross-arm "
        f"pre-rounding diff {audit['cross_arm']['update_pre_rounding_abs_diff']:.3e}, "
        f"written diff {audit['cross_arm']['written_abs_diff']:.3e}"
    )
    return ok


def check_bf16_adamw_cpu_replay() -> bool:
    """Round-73 check: CPU bf16 AdamW reproduces both archived write-backs.

    Confirms the mechanism behind the strict `adamw_delta` finding is
    standard bf16 rounding (the review's reproduction, made permanent): the
    archived parameter, gradient, step, and momentum of the audited element
    are replayed through a standard single-element torch bf16 AdamW for all
    three arms, and the write-backs must match the PPU values exactly.
    """

    json_path = (
        Path(__file__).resolve().parents[1] / "results" / "issue13"
        / "negative_length_crop_numeric_replay_original_step4_r70.json"
    )
    audit = json.load(open(json_path))["ulp_audit"]
    hyper = audit["hyperparameters"]
    ok = True
    details = []
    for mode, arm in audit["per_arm"].items():
        p = torch.nn.Parameter(
            torch.tensor([arm["theta_before"]], dtype=torch.bfloat16)
        )
        optimizer = torch.optim.AdamW(
            [p],
            lr=float(hyper["lr"]),
            weight_decay=float(hyper["weight_decay"]),
        )
        optimizer.state[p]["exp_avg"] = torch.tensor(
            [arm["exp_avg"]], dtype=torch.bfloat16
        )
        optimizer.state[p]["exp_avg_sq"] = torch.tensor(
            [arm["exp_avg_sq"]], dtype=torch.bfloat16
        )
        optimizer.state[p]["step"] = torch.tensor(float(arm["stored_step"]))
        p.grad = torch.tensor([arm["grad"]], dtype=torch.bfloat16)
        optimizer.step()
        written = float(p.detach().item())
        match = written == arm["written_param"]
        ok = ok and match
        details.append(f"{mode}: cpu={written!r} ppu={arm['written_param']!r} match={match}")
    print("bf16 adamw cpu replay: " + "; ".join(details))
    return ok


def main() -> int:
    results = {
        "adamw_restore": check_adamw_restore(),
        "capture_structure": check_structure(),
        "worst_columns": check_worst_columns(),
        "verdict_bounds": check_verdict(),
        "acceptance_exit_code": check_acceptance_exit_code(),
        "forward_nonfinite_verdict": check_forward_nonfinite_verdict(),
        "labels_misaligned_verdict": check_labels_misaligned_verdict(),
        "bf16_rounding_audit": check_bf16_rounding_audit(),
        "bf16_adamw_cpu_replay": check_bf16_adamw_cpu_replay(),
    }
    for name, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}: {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

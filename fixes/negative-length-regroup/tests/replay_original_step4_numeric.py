#!/usr/bin/env python3
"""Replay original optimizer step 4 with native, repeat, and crop arms.

Round-70 revision (review of ``2025475d``):

1. Every arm explicitly sets the regroup environment. Warmup, native, and
   native-repeat run with ``FLAGSCALE_NEGATIVE_LENGTH_REGROUP=0``; only the
   candidate arm sets ``FLAGSCALE_NEGATIVE_LENGTH_REGROUP=1`` and
   ``FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING=crop``. Each micro-batch
   records its actual forward widths and padded-position counts, and the run
   fails loudly when the candidate never actually crops a group.
2. Each micro-batch owns an independent capture record. The four records are
   no longer aliases of one dictionary, so every record holds exactly one
   cross-entropy and exactly ``queries * negative_slots`` negative rows
   (4 x 10 x 3 = 120 rows per arm, negative slots only 0/1/2).
3. Each arm restores the AdamW snapshot from an independent deep copy, so the
   ``step`` tensor is no longer mutated in place across arms. The optimizer
   state signature (step value, momentum hashes) is recorded before and after
   the update, gradients are captured both before and after clipping, and the
   parameter update ``after - before`` is compared against the native repeat
   calibration with documented tolerance bounds.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf


FIX_DIR = Path(__file__).resolve().parents[1]
SOURCE = FIX_DIR / "src" / "flagscale" / "train" / "losses" / "retrieval.py"

# Candidate error is accepted against documented bounds, not against zero.
# Primary basis: the same-snapshot native-repeat run, which measures the
# noise of the unchanged path on this device; the bound is
# TOLERANCE_MULTIPLIER x that noise. When the calibration itself is bitwise
# zero (fully deterministic path), a bf16 re-rounding floor applies instead:
# BF16_RELATIVE_FLOOR is 8 x the bf16 machine epsilon (2**-8) on relative L2,
# and the absolute floor scales that by the largest reference magnitude.
TOLERANCE_MULTIPLIER = 4.0
BF16_RELATIVE_FLOOR = 8 * 2.0**-8

ARM_ENVIRONMENT = {
    "native": {"FLAGSCALE_NEGATIVE_LENGTH_REGROUP": "0"},
    "native_repeat": {"FLAGSCALE_NEGATIVE_LENGTH_REGROUP": "0"},
    "candidate": {
        "FLAGSCALE_NEGATIVE_LENGTH_REGROUP": "1",
        "FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING": "crop",
    },
}


def apply_arm_environment(mode: str) -> dict:
    applied = {}
    for key in ("FLAGSCALE_NEGATIVE_LENGTH_REGROUP", "FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING"):
        if key in ARM_ENVIRONMENT[mode]:
            os.environ[key] = ARM_ENVIRONMENT[mode][key]
        else:
            os.environ.pop(key, None)
        applied[key] = os.environ.get(key)
    return applied


def load_loss_module():
    spec = importlib.util.spec_from_file_location(
        "flagscale.train.losses.retrieval", SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def sha256_state(state: dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        if isinstance(value, torch.Tensor):
            digest.update(key.encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(str(value.dtype).encode())
            digest.update(tensor_bytes(value))
        else:
            digest.update(repr((key, value)).encode())
    return digest.hexdigest()


def capture_rng():
    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def state_to_cpu(state):
    moved = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.detach().cpu().clone()
        elif isinstance(value, dict):
            moved[key] = state_to_cpu(value)
        elif isinstance(value, list):
            moved[key] = [
                item.detach().cpu().clone()
                if isinstance(item, torch.Tensor)
                else copy.deepcopy(item)
                for item in value
            ]
        else:
            moved[key] = copy.deepcopy(value)
    return moved


def fingerprint_features(features):
    if not isinstance(features, dict):
        features = features[0]
    return {
        key: {
            "shape": list(value.shape),
            "sha256": hashlib.sha256(tensor_bytes(value)).hexdigest(),
        }
        for key, value in features.items()
        if isinstance(value, torch.Tensor)
    }


def row_signatures(features):
    if not isinstance(features, dict):
        features = features[0]
    rows = []
    for query, (input_ids, attention_mask) in enumerate(
        zip(
            features["input_ids"],
            features["attention_mask"],
            strict=True,
        )
    ):
        valid_mask = attention_mask.bool()
        rows.append(
            {
                "query": query,
                "full_width": int(input_ids.shape[0]),
                "valid_tokens": int(valid_mask.sum().item()),
                "valid_token_ids_sha256": hashlib.sha256(
                    tensor_bytes(input_ids[valid_mask])
                ).hexdigest(),
                "full_attention_mask_sha256": hashlib.sha256(
                    tensor_bytes(attention_mask)
                ).hexdigest(),
                "mask_is_right_padded": bool(
                    torch.equal(
                        attention_mask,
                        (
                            torch.arange(
                                attention_mask.shape[0],
                                device=attention_mask.device,
                            )
                            < valid_mask.sum()
                        ).to(attention_mask.dtype),
                    )
                ),
                "padded_positions": int(
                    attention_mask.shape[0] - valid_mask.sum().item()
                ),
            }
        )
    return rows


def finite_report(state):
    return [
        key
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
        and not bool(torch.isfinite(value.detach().cpu()).all())
    ]


def category(key: str) -> str:
    if key.startswith("backbone.embeddings"):
        return "embeddings"
    if "attention" in key:
        return "attention"
    if ".intermediate.dense." in key or ".output.dense." in key:
        return "gemm"
    if "LayerNorm" in key or "layer_norm" in key:
        return "layernorm"
    if "pooler" in key:
        return "pooler"
    return "other"


def compare_tensors(reference, candidate):
    if reference.shape != candidate.shape:
        raise RuntimeError(
            f"shape mismatch: {tuple(reference.shape)} vs {tuple(candidate.shape)}"
        )
    reference_float = reference.detach().cpu().float()
    candidate_float = candidate.detach().cpu().float()
    difference = (candidate_float - reference_float).abs()
    reference_norm = float(torch.linalg.vector_norm(reference_float))
    difference_norm = float(torch.linalg.vector_norm(difference))
    reference_max = float(reference_float.abs().max())
    max_abs = float(difference.max())
    worst = int(difference.argmax()) if difference.numel() else 0
    return {
        "max_abs": max_abs,
        "mean_abs": float(difference.mean()) if reference.numel() else 0.0,
        "reference_max_abs": reference_max,
        "relative_to_reference_max": max_abs / max(reference_max, 1e-12),
        "reference_l2_norm": reference_norm,
        "difference_l2_norm": difference_norm,
        "relative_l2": difference_norm / max(reference_norm, 1e-12),
        "different": bool(torch.any(difference > 0)),
        "nonfinite_reference": bool(torch.any(~torch.isfinite(reference_float))),
        "nonfinite_candidate": bool(
            torch.any(~torch.isfinite(candidate_float))
        ),
        "flat_index_of_max_abs": worst,
    }


def verdict_for(comparison, calibration):
    """Compare one candidate-vs-native metric against its native-repeat bound.

    A comparison that involves non-finite values fails outright, regardless
    of the numeric bounds: NaN would otherwise slip through the max-abs
    comparison because every ordering against NaN is false.
    """

    reference_max_abs = float(comparison.get("reference_max_abs", 0.0))
    comparison_relative_l2 = float(
        comparison.get("relative_l2", comparison.get("max_relative_l2", 0.0))
    )
    calibration_relative_l2 = float(
        calibration.get("relative_l2", calibration.get("max_relative_l2", 0.0))
    )
    has_nonfinite = bool(comparison.get("nonfinite")) or any(
        isinstance(value, float) and (math.isnan(value) or math.isinf(value))
        for value in (comparison["max_abs"], comparison_relative_l2)
    )
    floor_abs = BF16_RELATIVE_FLOOR * max(reference_max_abs, 1e-12)
    bound_abs = max(
        TOLERANCE_MULTIPLIER * float(calibration["max_abs"]), floor_abs
    )
    bound_rel = max(
        TOLERANCE_MULTIPLIER * calibration_relative_l2,
        BF16_RELATIVE_FLOOR,
    )
    return {
        "max_abs": comparison["max_abs"],
        "max_abs_bound": bound_abs,
        "relative_l2": comparison_relative_l2,
        "relative_l2_bound": bound_rel,
        "calibration_max_abs": calibration["max_abs"],
        "calibration_relative_l2": calibration_relative_l2,
        "nonfinite": has_nonfinite,
        "pass": bool(
            not has_nonfinite
            and comparison["max_abs"] <= bound_abs
            and comparison_relative_l2 <= bound_rel
        ),
    }


MANDATORY_VERDICT_ITEMS = (
    "embedding_rows",
    "cross_entropy_logits",
    "pre_clip_gradients",
    "post_clip_gradients",
    "adamw_delta",
    "post_adamw_parameters",
    "forward_finiteness",
    "labels_expected",
)


def overall_acceptance(verdicts, nonfinite_clean, mode):
    """Aggregate the per-item verdicts into one acceptance decision.

    ``verdicts`` maps item name -> {"pass": bool}; ``nonfinite_clean`` is a
    single bool for "no non-finite gradients, deltas, or parameters in any
    arm". Every mandatory item must pass; per-item diagnostics stay in the
    JSON either way. Only the exit-code handling differs between modes (see
    ``main``): acceptance mode fails the process, diagnostic mode does not.
    """

    failed_items = [
        name for name in MANDATORY_VERDICT_ITEMS if not verdicts[name]["pass"]
    ]
    return {
        "mode": mode,
        "mandatory_items": list(MANDATORY_VERDICT_ITEMS),
        "failed_items": failed_items,
        "nonfinite_clean": bool(nonfinite_clean),
        "pass": bool(not failed_items and nonfinite_clean),
    }


def labels_acceptance(captured, queries, negative_slots):
    """Verify cross-entropy labels across arms against the expected layout.

    ``captured`` is a per-micro list of ``{arm: labels}`` dictionaries.
    Labels must be identical across arms and must place the positive at
    column ``query * (1 + negative_slots)`` for every query.
    """

    expected = torch.arange(queries) * (1 + negative_slots)
    equal = True
    match = True
    for entry in captured:
        labels = [
            entry[mode]
            for mode in ("native", "native_repeat", "candidate")
        ]
        for value in labels:
            if value is None or not torch.equal(value, expected):
                match = False
        if not all(
            bool(torch.equal(value, labels[0])) for value in labels
        ):
            equal = False
    return {
        "labels_equal_across_arms": bool(equal),
        "labels_match_expected_arange": bool(match),
        "pass": bool(equal and match),
    }


def bf16_rounding_audit(per_arm_inputs, hyperparameters):
    """fp64 emulation of one AdamW element update, native vs candidate.

    ``per_arm_inputs`` maps arm -> {theta0, grad, exp_avg, exp_avg_sq, step,
    written} for a single representative element (all tensors, one value
    each, except ``step``). The emulation reproduces the decoupled-weight-
    decay AdamW update in float64 and reports the pre-rounding result next
    to the value actually written back, rounded to the write-back dtype, so
    a one-quantum write-back difference can be attributed to storage
    rounding or not. The write-back dtype's grid step at the parameter
    magnitude is reported alongside, because an observed quantum that does
    not match that grid points at a different storage format downstream.
    """

    lr = float(hyperparameters["lr"])
    weight_decay = float(hyperparameters["weight_decay"])
    beta1 = float(hyperparameters["beta1"])
    beta2 = float(hyperparameters["beta2"])
    eps = float(hyperparameters["eps"])
    per_arm = {}
    for mode, inputs in per_arm_inputs.items():
        theta0 = inputs["theta0"].double()
        grad = inputs["grad"].double()
        m_stored = inputs["exp_avg"].double()
        v_stored = inputs["exp_avg_sq"].double()
        stored_step = int(inputs["step"])
        written = inputs["written"].double()
        round_dtype = inputs["written"].dtype
        finfo = torch.finfo(round_dtype)
        # AdamW semantics: the stored state is the pre-update value; the
        # optimizer increments the step, folds the current gradient into the
        # moments, and then applies the bias-corrected update.
        step_used = stored_step + 1
        m_used = beta1 * m_stored + (1 - beta1) * grad
        v_used = beta2 * v_stored + (1 - beta2) * grad * grad
        m_hat = m_used / (1 - beta1**step_used)
        v_hat = v_used / (1 - beta2**step_used)
        delta_fp64 = lr * weight_decay * theta0 + lr * m_hat / (
            v_hat.sqrt() + eps
        )
        theta_pre = theta0 - delta_fp64
        rounded = theta_pre.to(round_dtype).double()
        scale = float(theta0.abs())
        per_arm[mode] = {
            "stored_step": stored_step,
            "step_used": step_used,
            "theta_before": float(theta0),
            "grad": float(grad),
            "exp_avg": float(m_stored),
            "exp_avg_sq": float(v_stored),
            "update_pre_rounding_fp64": float(delta_fp64),
            "theta_pre_rounding_fp64": float(theta_pre),
            "rounding_of_pre": float(rounded),
            "round_dtype": str(round_dtype),
            "written_param": float(written),
            "writeback_matches_rounded_pre": bool(
                float(rounded) == float(written)
            ),
            "param_update_written": float(written - theta0),
            "ulp_at_theta_before": (
                math.ldexp(finfo.eps, math.floor(math.log2(scale)))
                if scale > 0
                else None
            ),
        }
    native = per_arm.get("native", {})
    candidate = per_arm.get("candidate", {})
    cross_arm = None
    if native and candidate:
        pre_diff = abs(
            candidate["theta_pre_rounding_fp64"]
            - native["theta_pre_rounding_fp64"]
        )
        cross_arm = {
            "grad_abs_diff": abs(candidate["grad"] - native["grad"]),
            "update_pre_rounding_abs_diff": abs(
                candidate["update_pre_rounding_fp64"]
                - native["update_pre_rounding_fp64"]
            ),
            "theta_pre_rounding_abs_diff": pre_diff,
            "written_abs_diff": abs(
                candidate["written_param"] - native["written_param"]
            ),
            "pre_rounding_diff_in_quanta": (
                pre_diff / native["ulp_at_theta_before"]
                if native["ulp_at_theta_before"]
                else None
            ),
        }
    return {
        "hyperparameters": hyperparameters,
        "per_arm": per_arm,
        "cross_arm": cross_arm,
    }


def decide_exit_code(critical_failures, overall, acceptance_mode):
    """Map run outcome to the process exit code.

    0 ok; 2 structural failure (capture/crop/snapshot assertions); 3
    acceptance-mode precision failure. Diagnostic mode reports a precision
    failure in the JSON but still exits 0.
    """

    if critical_failures:
        return 2
    if acceptance_mode and not overall["pass"]:
        return 3
    return 0


def adamw_update_summary(delta_items, post_items, flat_comparison):
    """Summarize the per-tensor AdamW update comparison from raw items.

    Reports the update-delta error and the post-update parameter error as
    separate quantities: how many tensors differ and exceed the per-tensor
    floor, the concatenated relative L2 of all deltas, the worst per-tensor
    relative L2 with its key, and the top offenders with the native update
    magnitude next to the difference so the size of the perturbation can be
    judged directly.
    """

    differing = [item for item in delta_items if item["different"]]
    floor = BF16_RELATIVE_FLOOR
    over_floor = [item for item in delta_items if item["relative_l2"] > floor]
    worst = max(delta_items, key=lambda item: item["relative_l2"], default=None)
    top = sorted(delta_items, key=lambda item: -item["relative_l2"])[:10]
    return {
        "delta_tensor_count": len(delta_items),
        "differing_tensor_count": len(differing),
        "over_floor_tensor_count": len(over_floor),
        "per_tensor_floor_relative_l2": floor,
        "overall_flat_max_abs": flat_comparison["max_abs"],
        "overall_flat_relative_l2": flat_comparison["relative_l2"],
        "worst_per_tensor": {
            "key": worst["key"] if worst else None,
            "relative_l2": worst["relative_l2"] if worst else 0.0,
            "max_abs": worst["max_abs"] if worst else 0.0,
            "native_update_max_abs": worst["reference_max_abs"] if worst else 0.0,
            "native_update_l2_norm": worst["reference_l2_norm"] if worst else 0.0,
            "difference_l2_norm": worst["difference_l2_norm"] if worst else 0.0,
        },
        "top_offenders": [
            {
                "key": item["key"],
                "relative_l2": item["relative_l2"],
                "max_abs": item["max_abs"],
                "native_update_max_abs": item["reference_max_abs"],
                "native_update_l2_norm": item["reference_l2_norm"],
                "difference_l2_norm": item["difference_l2_norm"],
            }
            for item in top
        ],
        "post_adamw_differing_tensor_count": sum(
            item["different"] for item in post_items
        ),
        "post_adamw_over_floor_tensor_count": sum(
            item["relative_l2"] > floor for item in post_items
        ),
    }


def summarize_tensor_comparison(items):
    first = items[0] if items else None
    if first is None or isinstance(first, torch.Tensor) or (
        isinstance(first, dict) and "key" not in first
    ):
        return summarize_row_comparison(items)
    worst = max(items, key=lambda item: item["max_abs"], default=None)
    worst_relative = max(
        items, key=lambda item: item["relative_l2"], default=None
    )
    categories = {}
    for item in items:
        bucket = categories.setdefault(
            category(item["key"]),
            {
                "tensor_count": 0,
                "different_tensor_count": 0,
                "max_abs": 0.0,
                "max_relative_l2": 0.0,
                "worst_key": None,
            },
        )
        bucket["tensor_count"] += 1
        bucket["different_tensor_count"] += int(item["different"])
        if item["max_abs"] > bucket["max_abs"]:
            bucket["max_abs"] = item["max_abs"]
            bucket["worst_key"] = item["key"]
        if item["relative_l2"] > bucket["max_relative_l2"]:
            bucket["max_relative_l2"] = item["relative_l2"]
    return {
        "tensor_count": len(items),
        "different_tensor_count": sum(item["different"] for item in items),
        "max_abs": max((item["max_abs"] for item in items), default=0.0),
        "max_relative_l2": max(
            (item["relative_l2"] for item in items), default=0.0
        ),
        "reference_max_abs": max(
            (item["reference_max_abs"] for item in items), default=0.0
        ),
        "nonfinite": any(
            item["nonfinite_reference"] or item["nonfinite_candidate"]
            for item in items
        ),
        "worst_abs_key": worst["key"] if worst else None,
        "worst_abs": worst["max_abs"] if worst else 0.0,
        "worst_relative_l2_key": worst_relative["key"] if worst_relative else None,
        "worst_relative_l2": worst_relative["relative_l2"]
        if worst_relative
        else 0.0,
        "categories": categories,
        "nonfinite_tensor_count": sum(
            item["nonfinite_reference"] or item["nonfinite_candidate"]
            for item in items
        ),
    }


def summarize_row_comparison(items):
    worst = max(items, key=lambda item: item["max_abs"], default=None)
    worst_relative = max(
        items, key=lambda item: item["relative_l2"], default=None
    )
    return {
        "row_count": len(items),
        "different_row_count": sum(item["different"] for item in items),
        "max_abs": max((item["max_abs"] for item in items), default=0.0),
        "max_relative_l2": max(
            (item["relative_l2"] for item in items), default=0.0
        ),
        "reference_max_abs": max(
            (item["reference_max_abs"] for item in items), default=0.0
        ),
        "nonfinite": any(
            item["nonfinite_reference"] or item["nonfinite_candidate"]
            for item in items
        ),
        "worst_abs_micro": worst["micro"] if worst else None,
        **(
            {
                "worst_abs_query": worst["query"],
                "worst_abs_negative_slot": worst["negative_slot"],
            }
            if worst and "query" in worst
            else {}
        ),
        **(
            {
                "worst_relative_l2_micro": worst_relative["micro"],
                "worst_relative_l2_query": worst_relative["query"],
                "worst_relative_l2_negative_slot": worst_relative[
                    "negative_slot"
                ],
            }
            if worst_relative and "query" in worst_relative
            else {}
        ),
        "nonfinite_row_count": sum(
            item["nonfinite_reference"] or item["nonfinite_candidate"]
            for item in items
        ),
    }


def dropout_report(model):
    modules = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout):
            modules.append(
                {
                    "name": name,
                    "p": float(module.p),
                    "training": bool(module.training),
                }
            )
    return modules


def optimizer_state_signature(optimizer):
    """Hash the optimizer state so the restored snapshot can be verified."""

    step_values = set()
    exp_avg_digest = hashlib.sha256()
    exp_avg_sq_digest = hashlib.sha256()
    state_count = 0
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter)
            if not state or "exp_avg" not in state:
                continue
            state_count += 1
            if "step" in state:
                step = state["step"]
                if isinstance(step, torch.Tensor):
                    step_values.add(float(step.detach().cpu().item()))
                else:
                    step_values.add(float(step))
            exp_avg_digest.update(tensor_bytes(state["exp_avg"]))
            exp_avg_sq_digest.update(tensor_bytes(state["exp_avg_sq"]))
    return {
        "state_count": state_count,
        "step_values": sorted(step_values),
        "exp_avg_sha256": exp_avg_digest.hexdigest(),
        "exp_avg_sq_sha256": exp_avg_sq_digest.hexdigest(),
    }


ARM_CONTEXT = {"mode": None}


def install_regroup_proxy(loss_module, regroup_log):
    """Record the regroup branch decision and its exact permutation.

    The proxy replicates the deterministic ordering of
    ``_negative_length_regroup_embeddings`` (descending valid-token length,
    ties by original index) and verifies it against the captured forward
    rows, so every candidate row carries its original
    ``(query, negative_slot)`` label. It never changes behaviour: the wrapped
    call runs unchanged.
    """

    from flagscale.models.retrieval import unwrap_model

    original_regroup = loss_module._negative_length_regroup_embeddings

    def proxy(model, batch, device, negative_keys):
        env_seen = {
            "FLAGSCALE_NEGATIVE_LENGTH_REGROUP": os.environ.get(
                "FLAGSCALE_NEGATIVE_LENGTH_REGROUP"
            ),
            "FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING": os.environ.get(
                "FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING"
            ),
        }
        result = original_regroup(model, batch, device, negative_keys)
        entry = {
            "arm": ARM_CONTEXT.get("mode"),
            "engaged": result is not None,
            "env_seen": env_seen,
            "groups": None,
        }
        engaged_expected = env_seen[
            "FLAGSCALE_NEGATIVE_LENGTH_REGROUP"
        ] in {"1", "true", "on"} and bool(negative_keys)
        if result is not None and engaged_expected:
            texts = [
                text for key in negative_keys for text in batch[key]
            ]
            group_size = len(batch[negative_keys[0]])
            features = unwrap_model(model).prepare_embedding_inputs(texts)
            mask = features["attention_mask"]
            lengths = mask.sum(dim=-1).tolist()
            order = sorted(
                range(len(texts)), key=lambda index: (-lengths[index], index)
            )
            per_text_sha = []
            for index in range(len(texts)):
                ids = features["input_ids"][index]
                valid = mask[index].bool()
                per_text_sha.append(
                    hashlib.sha256(tensor_bytes(ids[valid])).hexdigest()
                )
            groups = []
            for start in range(0, len(order), group_size):
                indices = order[start : start + group_size]
                groups.append(
                    {
                        "row_to_original": [int(o) for o in indices],
                        "original_to_slot_query": [
                            [int(o // group_size), int(o % group_size)]
                            for o in indices
                        ],
                        "group_width": int(max(lengths[o] for o in indices)),
                        "row_valid_token_sha": [per_text_sha[o] for o in indices],
                    }
                )
            entry["groups"] = groups
            entry["full_width"] = int(mask.shape[1])
        regroup_log.append(entry)
        return result

    loss_module._negative_length_regroup_embeddings = proxy
    return original_regroup


def verify_capture_structure(records, micro_count, queries, negative_slots):
    """Assert every micro-batch owns an independent, well-formed record."""

    violations = []
    if len(records) != micro_count:
        violations.append(
            f"record count {len(records)} != micro count {micro_count}"
        )
        return violations
    negative_total = 0
    for micro_index, record in enumerate(records):
        if record is None:
            violations.append(f"micro {micro_index}: record is None")
            continue
        calls = record["model_calls"]
        if len(calls) != 2 + negative_slots:
            violations.append(
                f"micro {micro_index}: {len(calls)} model calls != "
                f"{2 + negative_slots}"
            )
        for call_index, call in enumerate(calls):
            rows = call["row_signatures"]
            if len(rows) != queries:
                violations.append(
                    f"micro {micro_index} call {call_index}: {len(rows)} rows "
                    f"!= {queries}"
                )
        cross_entropy = record["cross_entropy"]
        if cross_entropy is None:
            violations.append(f"micro {micro_index}: no cross-entropy captured")
        else:
            labels = cross_entropy["labels"]
            if list(labels.shape) != [queries]:
                violations.append(
                    f"micro {micro_index}: labels shape {list(labels.shape)} "
                    f"!= [{queries}]"
                )
        negative_rows = 0
        for call in calls[2:]:
            negative_rows += len(call["row_signatures"])
        if negative_rows != queries * negative_slots:
            violations.append(
                f"micro {micro_index}: {negative_rows} negative rows != "
                f"{queries * negative_slots}"
            )
        negative_total += negative_rows
    expected_total = micro_count * queries * negative_slots
    if negative_total != expected_total:
        violations.append(
            f"total negative rows {negative_total} != {expected_total}"
        )
    return violations


def worst_logit_columns(native_logits, candidate_logits, queries, negative_slots):
    """Per-column worst differences, labelled by (query, slot)."""

    difference = (candidate_logits.float() - native_logits.float()).abs()
    columns = difference.max(dim=0).values
    top_count = min(6, columns.numel())
    top = torch.topk(columns, k=top_count)
    labelled = []
    for value, column in zip(
        top.values.tolist(), top.indices.tolist(), strict=True
    ):
        query, remainder = divmod(int(column), 1 + negative_slots)
        labelled.append(
            {
                "column": int(column),
                "query": query,
                "negative_slot": None if remainder == 0 else remainder - 1,
                "max_abs": value,
            }
        )
    return labelled


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", required=True)
    parser.add_argument("--device", type=int, default=6)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--target-step", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--acceptance",
        action="store_true",
        help=(
            "acceptance mode: exit non-zero when any mandatory precision "
            "verdict fails or non-finite values appear; without this flag "
            "the run is diagnostic and only structural failures affect the "
            "exit code"
        ),
    )
    args = parser.parse_args()
    if args.target_step != args.warmup_steps:
        raise SystemExit("target step must immediately follow warmup steps")

    loss_module = load_loss_module()
    from flagscale.models.retrieval import build_retrieval_model
    from flagscale.train.datasets.retrieval import build_split_loaders
    from flagscale.train.losses.retrieval import loss_for_batch
    from flagscale.train.train_retrieval import (
        autocast_context,
        build_optimizer,
        init_distributed,
    )

    config = OmegaConf.load(args.conf)
    os.environ.setdefault("FLAGSCALE_DEVICE", "cuda")
    _, _, device, _ = init_distributed(
        OmegaConf.create({"device_type": "cuda"})
    )
    torch.cuda.set_device(device)
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    model, processor = build_retrieval_model(
        str(config.model.model_type), config.model, device
    )
    model.eval()
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = build_optimizer(
        config.optimizer, trainable, allow_adafactor=False
    )
    loaders = build_split_loaders(
        str(config.task),
        config.data,
        int(config.batch_size),
        pin_memory=False,
        seed=int(config.seed),
    )
    stream = iter(loaders[0])
    needed_batches = (args.target_step + 1) * args.accum
    all_batches = [next(stream) for _ in range(needed_batches)]
    target_batches = all_batches[needed_batches - args.accum :]

    queries = int(config.batch_size)
    negative_slots = int(config.data.num_negatives)
    micro_count = args.accum
    expected_negative_rows = micro_count * queries * negative_slots

    regroup_log = []
    install_regroup_proxy(loss_module, regroup_log)

    def optimizer_step(batches, capture=False):
        applied_env = apply_arm_environment(ARM_CONTEXT["mode"])
        optimizer.zero_grad(set_to_none=True)
        losses = []
        records = []
        original_cross_entropy = loss_module.F.cross_entropy

        def cross_entropy_proxy(input, target, *args, **kwargs):
            current_record["cross_entropy"] = {
                "logits": input.detach().cpu().clone(),
                "labels": target.detach().cpu().clone(),
            }
            return original_cross_entropy(input, target, *args, **kwargs)

        loss_module.F.cross_entropy = cross_entropy_proxy
        forward_calls = []

        def forward_hook(module, features, output):
            if isinstance(features, tuple):
                features = features[0]
            embedding = (
                output["sentence_embedding"]
                if isinstance(output, dict) and "sentence_embedding" in output
                else output
            )
            record = {
                "input_features": fingerprint_features(features),
                "row_signatures": row_signatures(features),
                "embedding": embedding.detach().cpu(),
            }
            forward_calls.append(record)
            current_record["model_calls"].append(record)

        handle = None
        if capture:
            handle = model.register_forward_hook(forward_hook)
        try:
            for micro_index, batch in enumerate(batches):
                # A fresh record per micro-batch; records never alias each
                # other, so every record keeps exactly its own calls and its
                # own cross-entropy capture.
                current_record = {
                    "micro": micro_index,
                    "model_calls": [],
                    "cross_entropy": None,
                }
                records.append(current_record)
                with autocast_context(
                    device, str(config.model.torch_dtype)
                ):
                    loss = loss_for_batch(
                        model,
                        processor,
                        str(config.task),
                        batch,
                        device,
                        float(config.temperature),
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss")
                losses.append(float(loss.detach()))
                (loss / args.accum).backward()
            # Gradients as accumulated by the four micro-batches, before any
            # clipping, so the crop path can be compared at both stages.
            pre_clip_grads = {
                name: parameter.grad.detach().cpu().clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
            pre_clip_norm = torch.nn.utils.clip_grad_norm_(
                trainable, args.max_grad_norm
            )
            post_clip_norm = torch.norm(
                torch.stack(
                    [
                        parameter.grad.norm()
                        for parameter in trainable
                        if parameter.grad is not None
                    ]
                )
            )
            post_clip_grads = {
                name: parameter.grad.detach().cpu().clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
            before_named = {
                name: parameter.detach().clone()
                for name, parameter in model.named_parameters()
            }
            param_before_cpu = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.named_parameters()
            }
            # AdamW inputs for the fp64 rounding audit: exp_avg/exp_avg_sq as
            # they enter the step, per parameter.
            state_before = {}
            for name, parameter in model.named_parameters():
                state = optimizer.state.get(parameter)
                if state and "exp_avg" in state:
                    step_value = state.get("step")
                    state_before[name] = {
                        "exp_avg": state["exp_avg"].detach().cpu().clone(),
                        "exp_avg_sq": state["exp_avg_sq"].detach().cpu().clone(),
                        "step": (
                            float(step_value.item())
                            if isinstance(step_value, torch.Tensor)
                            else float(step_value)
                        ),
                    }
            optimizer.step()
            torch.cuda.synchronize(device)
            after_named = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.named_parameters()
            }
            deltas = {
                name: after_named[name] - before_named[name].cpu()
                for name in before_named
            }
        finally:
            loss_module.F.cross_entropy = original_cross_entropy
            if handle is not None:
                handle.remove()

        result = {
            "environment": applied_env,
            "losses": losses,
            "pre_clip_grad_norm": float(pre_clip_norm.detach()),
            "post_clip_grad_norm": float(post_clip_norm.detach()),
            "pre_clip_grad_sha256": sha256_state(pre_clip_grads),
            "post_clip_grad_sha256": sha256_state(post_clip_grads),
            "param_delta_sha256": sha256_state(deltas),
            "param_after_sha256": sha256_state(after_named),
            "nonfinite_gradients": finite_report(post_clip_grads),
            "nonfinite_pre_clip_gradients": finite_report(pre_clip_grads),
            "nonfinite_param_delta": finite_report(deltas),
            "nonfinite_param_after": finite_report(after_named),
        }
        hidden = {
            "losses": losses,
            "pre_clip_grads": pre_clip_grads,
            "post_clip_grads": post_clip_grads,
            "param_delta": deltas,
            "param_after": after_named,
            "param_before": param_before_cpu,
            "state_before": state_before,
            "records": records,
            "forward_calls": forward_calls,
        }
        return result, hidden

    # Warmup runs the unchanged path with regroup explicitly disabled.
    ARM_CONTEXT["mode"] = "native"
    warmup_env = apply_arm_environment("native")
    warmup_results = []
    for step in range(args.warmup_steps):
        start_index = step * args.accum
        result, _ = optimizer_step(
            all_batches[start_index : start_index + args.accum]
        )
        warmup_results.append({"step": step, **result})

    model_snapshot = state_to_cpu(model.state_dict())
    optimizer_snapshot = state_to_cpu(optimizer.state_dict())
    rng_snapshot = capture_rng()
    snapshot_signature = optimizer_state_signature(optimizer)

    arms = {}
    hidden_by_arm = {}
    arm_signatures = {}
    for mode in ("native", "native_repeat", "candidate"):
        ARM_CONTEXT["mode"] = mode
        model.load_state_dict(model_snapshot)
        # An independent deep copy per arm: torch optimizers keep CPU scalars
        # such as ``step`` in the loaded dict, and an in-place ``add_`` during
        # the update would otherwise leak into the next arm.
        optimizer.load_state_dict(copy.deepcopy(optimizer_snapshot))
        optimizer.zero_grad(set_to_none=True)
        restore_rng(rng_snapshot)
        signature_before = optimizer_state_signature(optimizer)
        result, hidden = optimizer_step(target_batches, capture=True)
        signature_after = optimizer_state_signature(optimizer)
        arm_signatures[mode] = {
            "before_update": signature_before,
            "after_update": signature_after,
        }
        arms[mode] = result
        hidden_by_arm[mode] = hidden

    critical_failures = []

    # --- capture structure: every micro-batch has its own record -------------
    for mode in ("native", "native_repeat", "candidate"):
        violations = verify_capture_structure(
            hidden_by_arm[mode]["records"],
            micro_count,
            queries,
            negative_slots,
        )
        if violations:
            critical_failures.extend(
                f"{mode}: {violation}" for violation in violations
            )

    # --- candidate engagement: regroup actually ran and actually cropped ----
    candidate_regroup = [
        entry for entry in regroup_log if entry["arm"] == "candidate"
    ]
    if len(candidate_regroup) != micro_count:
        critical_failures.append(
            f"candidate: {len(candidate_regroup)} regroup calls != "
            f"{micro_count} micro-batches"
        )
    candidate_engaged = bool(candidate_regroup) and all(
        entry["engaged"] for entry in candidate_regroup
    )
    if not candidate_engaged:
        critical_failures.append(
            "candidate: regroup branch did not engage on every micro-batch "
            f"(env seen: {[entry['env_seen'] for entry in candidate_regroup]})"
        )

    native_by_position = {}
    native_repeat_by_position = {}
    candidate_rows_by_call = {}
    for mode in ("native", "native_repeat", "candidate"):
        for micro_index, record in enumerate(
            hidden_by_arm[mode]["records"]
        ):
            for call_index, call in enumerate(record["model_calls"]):
                for row in call["row_signatures"]:
                    metadata = {
                        "micro": micro_index,
                        "model_call": call_index,
                        "row": row,
                        "embedding": call["embedding"][row["query"]],
                    }
                    if call_index < 2:
                        metadata["kind"] = (
                            "anchor" if call_index == 0 else "positive"
                        )
                        metadata["negative_slot"] = None
                        continue
                    metadata["kind"] = "negative"
                    if mode == "candidate":
                        # group coordinate; the original (slot, query) is
                        # recovered through the recorded permutation.
                        candidate_rows_by_call.setdefault(
                            (micro_index, call_index), {}
                        )[row["query"]] = metadata
                        continue
                    metadata["negative_slot"] = call_index - 2
                    position = (
                        micro_index,
                        metadata["negative_slot"],
                        row["query"],
                    )
                    if mode == "native":
                        native_by_position[position] = metadata
                    else:
                        native_repeat_by_position[position] = metadata

    # --- crop verification --------------------------------------------------
    crop_verification = {"per_micro": [], "crop_hit_micros": []}
    native_negative_width = max(
        metadata["row"]["full_width"]
        for metadata in native_by_position.values()
    )
    for micro_index in range(micro_count):
        native_padded = sum(
            metadata["row"]["padded_positions"]
            for (micro, _, _), metadata in native_by_position.items()
            if micro == micro_index
        )
        candidate_rows = [
            metadata
            for (micro, _), metadata in candidate_rows_by_call.items()
            if micro == micro_index
            for metadata in metadata.values()
        ]
        candidate_padded = sum(
            row["row"]["padded_positions"] for row in candidate_rows
        )
        candidate_widths = sorted(
            set(row["row"]["full_width"] for row in candidate_rows)
        )
        hit = (
            candidate_padded < native_padded
            and min(candidate_widths) < native_negative_width
        )
        if hit:
            crop_verification["crop_hit_micros"].append(micro_index)
        crop_verification["per_micro"].append(
            {
                "micro": micro_index,
                "native_padded_positions": native_padded,
                "candidate_padded_positions": candidate_padded,
                "candidate_forward_widths": candidate_widths,
                "native_forward_width": native_negative_width,
                "crop_hit": bool(hit),
            }
        )
    crop_verification["native_forward_width"] = native_negative_width
    crop_verification["any_crop_hit"] = bool(
        crop_verification["crop_hit_micros"]
    )
    if candidate_engaged and not crop_verification["any_crop_hit"]:
        critical_failures.append(
            "candidate: regroup engaged but no group was actually cropped "
            f"shorter than the native width {native_negative_width}"
        )

    # --- position-level embedding comparison (micro, query, slot) -----------
    # The candidate row for original (slot, query) comes from the recorded
    # regroup permutation: group g row r is original index
    # row_to_original[r] = slot * queries + query.
    embedding_comparisons = []
    calibration_rows = []
    position_id_mismatches = 0
    permutation_hash_mismatches = 0
    if candidate_engaged and len(candidate_regroup) == micro_count:
        for micro_index in range(micro_count):
            entry = candidate_regroup[micro_index]
            for group_index, group in enumerate(entry["groups"] or []):
                call_rows = candidate_rows_by_call.get(
                    (micro_index, 2 + group_index), {}
                )
                if len(call_rows) != queries:
                    critical_failures.append(
                        f"candidate micro {micro_index} group {group_index}: "
                        f"{len(call_rows)} rows != {queries}"
                    )
                    continue
                for row_position, original_index in enumerate(
                    group["row_to_original"]
                ):
                    slot, query = divmod(int(original_index), queries)
                    candidate_row = call_rows.get(row_position)
                    native_row = native_by_position.get(
                        (micro_index, slot, query)
                    )
                    repeat_row = (
                        # native_repeat uses the native path, so its call
                        # order already is the original slot order
                        native_repeat_by_position.get(
                            (micro_index, slot, query)
                        )
                    )
                    if candidate_row is None or native_row is None:
                        critical_failures.append(
                            f"missing negative row at micro {micro_index} slot "
                            f"{slot} query {query}"
                        )
                        continue
                    ids_match = (
                        native_row["row"]["valid_token_ids_sha256"]
                        == candidate_row["row"]["valid_token_ids_sha256"]
                    )
                    permutation_match = (
                        candidate_row["row"]["valid_token_ids_sha256"]
                        == group["row_valid_token_sha"][row_position]
                    )
                    if not permutation_match:
                        permutation_hash_mismatches += 1
                    if not ids_match:
                        position_id_mismatches += 1
                    embedding_comparisons.append(
                        {
                            "micro": micro_index,
                            "query": query,
                            "negative_slot": slot,
                            "group": group_index,
                            "group_row": row_position,
                            "token_ids_match": ids_match,
                            "permutation_matches_capture": permutation_match,
                            **compare_tensors(
                                native_row["embedding"],
                                candidate_row["embedding"],
                            ),
                        }
                    )
                    if repeat_row is not None:
                        calibration_rows.append(
                            {
                                "micro": micro_index,
                                "query": query,
                                "negative_slot": slot,
                                **compare_tensors(
                                    native_row["embedding"],
                                    repeat_row["embedding"],
                                ),
                            }
                        )
    else:
        critical_failures.append(
            "candidate permutation unavailable; position-level embedding "
            "comparison skipped"
        )
    if permutation_hash_mismatches:
        critical_failures.append(
            f"candidate permutation: {permutation_hash_mismatches} rows do not "
            "match the captured forward token hashes"
        )
    embedding_summary = summarize_row_comparison(embedding_comparisons)
    embedding_calibration = summarize_row_comparison(calibration_rows)

    # --- logits/labels ------------------------------------------------------
    logits_comparisons = []
    logits_calibration = []
    labels_captured = []
    for native_record, candidate_record, repeat_record in zip(
        hidden_by_arm["native"]["records"],
        hidden_by_arm["candidate"]["records"],
        hidden_by_arm["native_repeat"]["records"],
        strict=True,
    ):
        labels_captured.append(
            {
                "native": native_record["cross_entropy"]["labels"],
                "native_repeat": repeat_record["cross_entropy"]["labels"],
                "candidate": candidate_record["cross_entropy"]["labels"],
            }
        )
    labels_verdict = labels_acceptance(
        labels_captured, queries, negative_slots
    )
    labels_equal_across_arms = labels_verdict["labels_equal_across_arms"]
    labels_match_expected_arange = labels_verdict[
        "labels_match_expected_arange"
    ]
    expected_labels = torch.arange(queries) * (1 + negative_slots)
    for micro, (native_record, candidate_record, repeat_record) in enumerate(
        zip(
            hidden_by_arm["native"]["records"],
            hidden_by_arm["candidate"]["records"],
            hidden_by_arm["native_repeat"]["records"],
            strict=True,
        )
    ):
        native_ce = native_record["cross_entropy"]
        candidate_ce = candidate_record["cross_entropy"]
        repeat_ce = repeat_record["cross_entropy"]
        logits_comparisons.append(
            {
                "micro": micro,
                **compare_tensors(native_ce["logits"], candidate_ce["logits"]),
                "worst_columns": worst_logit_columns(
                    native_ce["logits"],
                    candidate_ce["logits"],
                    queries,
                    negative_slots,
                ),
            }
        )
        logits_calibration.append(
            {
                "micro": micro,
                **compare_tensors(native_ce["logits"], repeat_ce["logits"]),
            }
        )
    logits_summary = summarize_tensor_comparison(logits_comparisons)
    logits_calibration_summary = summarize_tensor_comparison(logits_calibration)
    native_losses = hidden_by_arm["native"]["losses"]
    repeat_losses = hidden_by_arm["native_repeat"]["losses"]
    losses_exact_repeat = native_losses == repeat_losses

    # --- gradient / optimizer-update comparisons ----------------------------
    def flat(tensors):
        return torch.cat(
            [value.reshape(-1) for _, value in sorted(tensors.items())]
        )

    native_pre = hidden_by_arm["native"]["pre_clip_grads"]
    candidate_pre = hidden_by_arm["candidate"]["pre_clip_grads"]
    repeat_pre = hidden_by_arm["native_repeat"]["pre_clip_grads"]
    native_post = hidden_by_arm["native"]["post_clip_grads"]
    candidate_post = hidden_by_arm["candidate"]["post_clip_grads"]
    repeat_post = hidden_by_arm["native_repeat"]["post_clip_grads"]
    candidate_delta = hidden_by_arm["candidate"]["param_delta"]
    native_delta = hidden_by_arm["native"]["param_delta"]
    repeat_delta = hidden_by_arm["native_repeat"]["param_delta"]
    candidate_after = hidden_by_arm["candidate"]["param_after"]
    native_after = hidden_by_arm["native"]["param_after"]
    repeat_after = hidden_by_arm["native_repeat"]["param_after"]

    pre_grad_items = [
        {"key": key, **compare_tensors(native_pre[key], candidate_pre[key])}
        for key in sorted(native_pre)
    ]
    pre_grad_calibration_items = [
        {"key": key, **compare_tensors(native_pre[key], repeat_pre[key])}
        for key in sorted(native_pre)
    ]
    grad_items = [
        {"key": key, **compare_tensors(native_post[key], candidate_post[key])}
        for key in sorted(native_post)
    ]
    grad_calibration_items = [
        {"key": key, **compare_tensors(native_post[key], repeat_post[key])}
        for key in sorted(native_post)
    ]
    adamw_items = [
        {"key": key, **compare_tensors(native_delta[key], candidate_delta[key])}
        for key in sorted(native_delta)
    ]
    adamw_calibration_items = [
        {"key": key, **compare_tensors(native_delta[key], repeat_delta[key])}
        for key in sorted(native_delta)
    ]
    post_adamw_items = [
        {"key": key, **compare_tensors(native_after[key], candidate_after[key])}
        for key in sorted(native_after)
    ]
    post_adamw_calibration_items = [
        {"key": key, **compare_tensors(native_after[key], repeat_after[key])}
        for key in sorted(native_after)
    ]

    pre_grad_summary = summarize_tensor_comparison(pre_grad_items)
    pre_grad_calibration_summary = summarize_tensor_comparison(
        pre_grad_calibration_items
    )
    grad_summary = summarize_tensor_comparison(grad_items)
    grad_calibration_summary = summarize_tensor_comparison(
        grad_calibration_items
    )
    adamw_summary = summarize_tensor_comparison(adamw_items)
    adamw_calibration_summary = summarize_tensor_comparison(
        adamw_calibration_items
    )
    post_adamw_summary = summarize_tensor_comparison(post_adamw_items)
    post_adamw_calibration_summary = summarize_tensor_comparison(
        post_adamw_calibration_items
    )
    adamw_comparison_flat = compare_tensors(
        flat(native_delta), flat(candidate_delta)
    )

    # --- bf16 rounding audit on the worst update tensor ---------------------
    ulp_audit = None
    if adamw_items:
        worst_delta = max(adamw_items, key=lambda item: item["relative_l2"])
        audit_key = worst_delta["key"]
        audit_element = int(worst_delta["flat_index_of_max_abs"])
        group = optimizer.param_groups[0]
        hyperparameters = {
            "lr": group["lr"],
            "weight_decay": group["weight_decay"],
            "beta1": group["betas"][0],
            "beta2": group["betas"][1],
            "eps": group["eps"],
        }
        per_arm_inputs = {}
        for mode in ("native", "native_repeat", "candidate"):
            hidden = hidden_by_arm[mode]
            state = hidden["state_before"].get(audit_key)
            if state is None:
                continue
            per_arm_inputs[mode] = {
                "theta0": hidden["param_before"][audit_key].reshape(-1)[audit_element],
                "grad": hidden["post_clip_grads"][audit_key].reshape(-1)[audit_element],
                "exp_avg": state["exp_avg"].reshape(-1)[audit_element],
                "exp_avg_sq": state["exp_avg_sq"].reshape(-1)[audit_element],
                "step": state["step"],
                "written": hidden["param_after"][audit_key].reshape(-1)[audit_element],
            }
        ulp_audit = bf16_rounding_audit(per_arm_inputs, hyperparameters)
        ulp_audit["tensor"] = audit_key
        ulp_audit["element_flat"] = audit_element
        ulp_audit["worst_per_tensor_relative_l2"] = worst_delta["relative_l2"]

    # --- forward finiteness and labels: mandatory acceptance items ----------
    def arm_forward_finite(mode):
        checks = {
            "model_call_embeddings": True,
            "cross_entropy_logits": True,
            "losses": True,
        }
        for record in hidden_by_arm[mode]["records"]:
            for call in record["model_calls"]:
                if not bool(torch.isfinite(call["embedding"]).all()):
                    checks["model_call_embeddings"] = False
            ce = record["cross_entropy"]
            if ce is not None and not bool(torch.isfinite(ce["logits"]).all()):
                checks["cross_entropy_logits"] = False
        if not all(
            math.isfinite(value) for value in hidden_by_arm[mode]["losses"]
        ):
            checks["losses"] = False
        return checks

    forward_finiteness = {
        mode: arm_forward_finite(mode)
        for mode in ("native", "native_repeat", "candidate")
    }
    forward_finite_ok = all(
        all(checks.values()) for checks in forward_finiteness.values()
    )

    # --- verdicts ------------------------------------------------------------
    verdicts = {
        "embedding_rows": verdict_for(
            embedding_summary, embedding_calibration
        ),
        "cross_entropy_logits": verdict_for(
            logits_summary, logits_calibration_summary
        ),
        "pre_clip_gradients": verdict_for(
            pre_grad_summary, pre_grad_calibration_summary
        ),
        "post_clip_gradients": verdict_for(
            grad_summary, grad_calibration_summary
        ),
        "adamw_delta": verdict_for(adamw_summary, adamw_calibration_summary),
        "post_adamw_parameters": verdict_for(
            post_adamw_summary, post_adamw_calibration_summary
        ),
        "forward_finiteness": {
            "pass": bool(forward_finite_ok),
            "per_arm": forward_finiteness,
        },
        "labels_expected": {
            "pass": bool(labels_verdict["pass"]),
            "labels_equal_across_arms": labels_verdict[
                "labels_equal_across_arms"
            ],
            "labels_match_expected_arange": labels_verdict[
                "labels_match_expected_arange"
            ],
            "expected_labels": expected_labels.tolist(),
        },
    }
    worst_logits_micro = logits_summary.get("worst_abs_micro")
    worst_logits_columns = None
    for item in logits_comparisons:
        if item["micro"] == worst_logits_micro and item["worst_columns"]:
            worst_logits_columns = item["worst_columns"][0]
            break
    first_divergence = {
        "embedding_rows": {
            "micro": embedding_summary.get("worst_abs_micro"),
            "query": embedding_summary.get("worst_abs_query"),
            "negative_slot": embedding_summary.get("worst_abs_negative_slot"),
            "max_abs": embedding_summary.get("max_abs"),
        },
        "cross_entropy_logits": {
            "micro": worst_logits_micro,
            "column": worst_logits_columns,
            "max_abs": logits_summary.get("max_abs"),
        },
        "pre_clip_gradients": {
            "key": pre_grad_summary.get("worst_abs_key"),
            "max_abs": pre_grad_summary.get("worst_abs"),
        },
        "post_clip_gradients": {
            "key": grad_summary.get("worst_abs_key"),
            "max_abs": grad_summary.get("worst_abs"),
        },
        "adamw_delta": {
            "key": adamw_summary.get("worst_abs_key"),
            "max_abs": adamw_summary.get("worst_abs"),
        },
        "post_adamw_parameters": {
            "key": post_adamw_summary.get("worst_abs_key"),
            "max_abs": post_adamw_summary.get("worst_abs"),
        },
    }

    # --- optimizer snapshot isolation ---------------------------------------
    expected_step = [float(args.warmup_steps)]
    steps_ok = True
    signatures_equal = True
    native_before = arm_signatures["native"]["before_update"]
    for mode in ("native", "native_repeat", "candidate"):
        signature = arm_signatures[mode]["before_update"]
        if signature["step_values"] != expected_step:
            steps_ok = False
        if (
            signature["exp_avg_sha256"] != native_before["exp_avg_sha256"]
            or signature["exp_avg_sq_sha256"]
            != native_before["exp_avg_sq_sha256"]
        ):
            signatures_equal = False
    if not steps_ok:
        critical_failures.append(
            "adamw snapshot: an arm did not start from step "
            f"{expected_step[0]} before its update (per-arm steps: "
            f"{[arm_signatures[m]['before_update']['step_values'] for m in arm_signatures]})"
        )
    if not signatures_equal:
        critical_failures.append(
            "adamw snapshot: momentum hashes differ across arms before the update"
        )

    # --- target window -------------------------------------------------------
    target_valid_tokens = []
    for batch in target_batches:
        total = 0
        for key in sorted(batch):
            features = model.prepare_embedding_inputs(batch[key])
            mask = features["attention_mask"]
            total += int(mask.sum().item())
        target_valid_tokens.append(total)

    result = {
        "schema_version": 2,
        "purpose": "original optimizer step 4 numeric replay (round-70 revision)",
        "environment": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "model_path": str(config.model.model_path),
            "arm_environment": ARM_ENVIRONMENT,
        },
        "config": {
            "max_length": int(config.model.max_length),
            "batch_size": queries,
            "negative_slots": negative_slots,
            "gradient_accumulation_steps": args.accum,
            "warmup_optimizer_steps": args.warmup_steps,
            "target_optimizer_step": args.target_step,
            "target_micro_batches": [16, 17, 18, 19],
            "target_valid_tokens": target_valid_tokens,
            "mode": "model.eval; all Dropout modules training=false",
            "dropout_report": dropout_report(model),
            "dtype": str(config.model.torch_dtype),
            "max_grad_norm": args.max_grad_norm,
        },
        "tolerance_basis": {
            "statement": (
                "candidate-vs-native max_abs and relative_l2 must stay within "
                f"{TOLERANCE_MULTIPLIER}x the same-snapshot native-repeat "
                "calibration (the measured noise of the unchanged path on this "
                "device). When that calibration is bitwise zero, a bf16 "
                "re-rounding floor applies instead: 8 x 2**-8 relative L2, and "
                "8 x 2**-8 x the largest reference magnitude on max_abs. The "
                "floor bounds only cover shape-induced bf16 re-rounding; "
                "larger deviations are reported as failures."
            ),
            "multiplier": TOLERANCE_MULTIPLIER,
            "bf16_relative_floor": BF16_RELATIVE_FLOOR,
        },
        "snapshots": {
            "model_state_sha256_before_target": sha256_state(model_snapshot),
            "optimizer_state_sha256_before_target": sha256_state(
                optimizer_snapshot
            ),
            "optimizer_signature_before_target": snapshot_signature,
            "cpu_rng_sha256": hashlib.sha256(
                repr(rng_snapshot["python"]).encode()
            ).hexdigest(),
            "torch_cpu_rng_sha256": hashlib.sha256(
                tensor_bytes(rng_snapshot["torch_cpu"])
            ).hexdigest(),
        },
        "arm_optimizer_signatures": arm_signatures,
        "warmup": warmup_results,
        "warmup_environment": warmup_env,
        "arms": arms,
        "regroup_calls": candidate_regroup,
        "crop_verification": crop_verification,
        "negative_position_alignment": {
            "native_negative_row_count": len(native_by_position),
            "candidate_negative_row_count": sum(
                len(rows) for rows in candidate_rows_by_call.values()
            ),
            "expected_negative_row_count": expected_negative_rows,
            "position_id_mismatches": position_id_mismatches,
            "permutation_hash_mismatches": permutation_hash_mismatches,
            "alignment_method": (
                "candidate rows carry their original (query, negative_slot) "
                "from the replicated regroup permutation, verified against "
                "captured token-id hashes; no multiset matching"
            ),
        },
        "embedding_comparison": {
            "per_row": embedding_comparisons,
            "summary": embedding_summary,
            "calibration_summary": embedding_calibration,
            "all_token_ids_match": position_id_mismatches == 0,
        },
        "logits_comparison": {
            "labels_equal_across_arms": labels_equal_across_arms,
            "labels_match_expected_arange": labels_match_expected_arange,
            "per_micro": logits_comparisons,
            "summary": logits_summary,
            "calibration_summary": logits_calibration_summary,
        },
        "losses": {
            "native": native_losses,
            "native_repeat": repeat_losses,
            "candidate": hidden_by_arm["candidate"]["losses"],
            "native_repeat_exactly_equal": losses_exact_repeat,
        },
        "gradient_comparison": {
            "pre_clip": {
                "per_tensor_candidate_vs_native": pre_grad_items,
                "per_tensor_native_repeat_calibration": pre_grad_calibration_items,
                "summary": pre_grad_summary,
                "calibration_summary": pre_grad_calibration_summary,
                "flat_candidate_vs_native": compare_tensors(
                    flat(native_pre), flat(candidate_pre)
                ),
                "flat_native_repeat_vs_native": compare_tensors(
                    flat(native_pre), flat(repeat_pre)
                ),
            },
            "post_clip": {
                "per_tensor_candidate_vs_native": grad_items,
                "per_tensor_native_repeat_calibration": grad_calibration_items,
                "summary": grad_summary,
                "calibration_summary": grad_calibration_summary,
                "flat_candidate_vs_native": compare_tensors(
                    flat(native_post), flat(candidate_post)
                ),
                "flat_native_repeat_vs_native": compare_tensors(
                    flat(native_post), flat(repeat_post)
                ),
            },
        },
        "adamw_comparison": {
            "per_tensor_candidate_vs_native_delta": adamw_items,
            "per_tensor_native_repeat_calibration": adamw_calibration_items,
            "summary": adamw_summary,
            "calibration_summary": adamw_calibration_summary,
            "flat_candidate_vs_native_delta": adamw_comparison_flat,
            "flat_native_repeat_vs_native_delta": compare_tensors(
                flat(native_delta), flat(repeat_delta)
            ),
            "post_adamw_per_tensor_candidate_vs_native": post_adamw_items,
            "post_adamw_per_tensor_native_repeat_calibration": post_adamw_calibration_items,
            "post_adamw_summary": post_adamw_summary,
            "post_adamw_calibration_summary": post_adamw_calibration_summary,
            "post_adamw_candidate_vs_native": compare_tensors(
                flat(native_after), flat(candidate_after)
            ),
            "post_adamw_native_repeat_vs_native": compare_tensors(
                flat(native_after), flat(repeat_after)
            ),
        },
        "verdicts": verdicts,
        "adamw_update_summary": adamw_update_summary(
            adamw_items, post_adamw_items, adamw_comparison_flat
        ),
        "ulp_audit": ulp_audit,
        "first_divergence": first_divergence,
        "critical_failures": critical_failures,
    }

    nonfinite_clean = not any(
        arms[mode][key]
        for mode in ("native", "native_repeat", "candidate")
        for key in (
            "nonfinite_gradients",
            "nonfinite_pre_clip_gradients",
            "nonfinite_param_delta",
            "nonfinite_param_after",
        )
    )
    result["overall_acceptance"] = overall_acceptance(
        verdicts,
        nonfinite_clean,
        "acceptance" if args.acceptance else "diagnostic",
    )

    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}")
    if critical_failures:
        for failure in critical_failures:
            print(f"CRITICAL: {failure}", file=sys.stderr)
    if args.acceptance and not result["overall_acceptance"]["pass"]:
        for item in result["overall_acceptance"]["failed_items"]:
            print(f"ACCEPTANCE FAIL: {item}", file=sys.stderr)
        if not nonfinite_clean:
            print("ACCEPTANCE FAIL: non-finite values present", file=sys.stderr)
    return decide_exit_code(
        critical_failures, result["overall_acceptance"], args.acceptance
    )


if __name__ == "__main__":
    raise SystemExit(main())

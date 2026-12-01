#!/usr/bin/env python3
"""Replay original optimizer step 4 with native, repeat, and crop arms."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
from pathlib import Path

import torch
from omegaconf import OmegaConf


FIX_DIR = Path(__file__).resolve().parents[1]
SOURCE = FIX_DIR / "src" / "flagscale" / "train" / "losses" / "retrieval.py"


def load_loss_module():
    spec = importlib.util.spec_from_file_location(
        "flagscale.train.losses.retrieval", SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    import sys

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
    worst = max(items, key=lambda item: item["max_abs"], default=None)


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", required=True)
    parser.add_argument("--device", type=int, default=6)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--target-step", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--output", required=True)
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
    warmup_batches = all_batches[: needed_batches - args.accum]
    target_batches = all_batches[needed_batches - args.accum :]

    def optimizer_step(batches, capture=False):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        current_record = {
            "model_calls": [],
            "cross_entropy": None,
        }
        records = [current_record for _ in batches]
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
                if capture:
                    current_record = records[micro_index]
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
            before_named = {
                name: parameter.detach().clone()
                for name, parameter in model.named_parameters()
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
            grads = {
                name: parameter.grad.detach().cpu().clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
        finally:
            loss_module.F.cross_entropy = original_cross_entropy
            if handle is not None:
                handle.remove()

        result = {
            "losses": losses,
            "pre_clip_grad_norm": float(pre_clip_norm.detach()),
            "post_clip_grad_norm": float(post_clip_norm.detach()),
            "grad_sha256": sha256_state(grads),
            "param_delta_sha256": sha256_state(deltas),
            "param_after_sha256": sha256_state(after_named),
            "nonfinite_gradients": finite_report(grads),
            "nonfinite_param_delta": finite_report(deltas),
            "nonfinite_param_after": finite_report(after_named),
        }
        hidden = {
            "grads": grads,
            "param_delta": deltas,
            "param_after": after_named,
            "records": records,
        }
        return result, hidden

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

    arms = {}
    hidden_by_arm = {}
    for mode in ("native", "native_repeat", "candidate"):
        model.load_state_dict(model_snapshot)
        optimizer.load_state_dict(optimizer_snapshot)
        optimizer.zero_grad(set_to_none=True)
        restore_rng(rng_snapshot)
        result, hidden = optimizer_step(target_batches, capture=True)
        arms[mode] = result
        hidden_by_arm[mode] = hidden

    def rows_for_arm(mode):
        rows = []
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
                        metadata["kind"] = "anchor" if call_index == 0 else "positive"
                        metadata["negative_slot"] = None
                    else:
                        metadata["kind"] = "negative"
                        metadata["negative_slot"] = call_index - 2
                    rows.append(metadata)
        return rows

    native_rows = rows_for_arm("native")
    candidate_rows = rows_for_arm("candidate")
    native_negative_rows = [
        row for row in native_rows if row["kind"] == "negative"
    ]
    candidate_negative_rows = [
        row for row in candidate_rows if row["kind"] == "negative"
    ]
    native_signature_counts = {}
    for row in native_negative_rows:
        signature = (
            row["micro"],
            row["row"]["valid_tokens"],
            row["row"]["valid_token_ids_sha256"],
        )
        native_signature_counts[signature] = (
            native_signature_counts.get(signature, 0) + 1
        )
    candidate_signature_counts = {}
    candidate_matches = []
    unmatched = []
    for candidate in candidate_negative_rows:
        signature = (
            candidate["micro"],
            candidate["row"]["valid_tokens"],
            candidate["row"]["valid_token_ids_sha256"],
        )
        candidate_signature_counts[signature] = (
            candidate_signature_counts.get(signature, 0) + 1
        )
        if native_signature_counts.get(signature, 0) > 0:
            native_signature_counts[signature] -= 1
            candidate_matches.append((candidate, signature))
        else:
            unmatched.append(candidate["row"])

    embedding_comparisons = []
    for candidate, signature in candidate_matches:
        native = next(
            row
            for row in native_negative_rows
            if (
                row["micro"],
                row["row"]["valid_tokens"],
                row["row"]["valid_token_ids_sha256"],
            )
            == signature
        )
        comparison = compare_tensors(
            native["embedding"], candidate["embedding"]
        )
        embedding_comparisons.append(
            {
                "micro": candidate["micro"],
                "query": candidate["row"]["query"],
                "negative_slot": candidate["negative_slot"],
                **comparison,
            }
        )

    native_negative_rows = []
    candidate_negative_rows = []
    native_negative_rows = [
        row for row in native_rows if row["kind"] == "negative"
    ]
    candidate_negative_rows = [
        row for row in candidate_rows if row["kind"] == "negative"
    ]

    logits_comparisons = []
    labels_equal = True
    for micro, (native_record, candidate_record) in enumerate(
        zip(
            hidden_by_arm["native"]["records"],
            hidden_by_arm["candidate"]["records"],
            strict=True,
        )
    ):
        native_ce = native_record["cross_entropy"]
        candidate_ce = candidate_record["cross_entropy"]
        labels_equal = labels_equal and bool(
            torch.equal(native_ce["labels"], candidate_ce["labels"])
        )
        comparison = compare_tensors(
            native_ce["logits"], candidate_ce["logits"]
        )
        logits_comparisons.append({"micro": micro, **comparison})

    candidate_grads = hidden_by_arm["candidate"]["grads"]
    native_grads = hidden_by_arm["native"]["grads"]
    native_repeat_grads = hidden_by_arm["native_repeat"]["grads"]
    candidate_delta = hidden_by_arm["candidate"]["param_delta"]
    native_delta = hidden_by_arm["native"]["param_delta"]
    native_repeat_delta = hidden_by_arm["native_repeat"]["param_delta"]
    candidate_after = hidden_by_arm["candidate"]["param_after"]
    native_after = hidden_by_arm["native"]["param_after"]
    native_repeat_after = hidden_by_arm["native_repeat"]["param_after"]
    gradient_comparison = compare_tensors(
        torch.cat([value.reshape(-1) for _, value in sorted(native_grads.items())]),
        torch.cat([value.reshape(-1) for _, value in sorted(candidate_grads.items())]),
    )
    gradient_calibration = compare_tensors(
        torch.cat([value.reshape(-1) for _, value in sorted(native_grads.items())]),
        torch.cat([value.reshape(-1) for _, value in sorted(native_repeat_grads.items())]),
    )
    grad_items = [
        {"key": key, **compare_tensors(native_grads[key], candidate_grads[key])}
        for key in sorted(native_grads)
    ]
    grad_calibration_items = [
        {"key": key, **compare_tensors(native_grads[key], native_repeat_grads[key])}
        for key in sorted(native_grads)
    ]
    adamw_items = [
        {"key": key, **compare_tensors(native_delta[key], candidate_delta[key])}
        for key in sorted(native_delta)
    ]
    adamw_calibration_items = [
        {"key": key, **compare_tensors(native_delta[key], native_repeat_delta[key])}
        for key in sorted(native_delta)
    ]

    target_valid_tokens = []
    for batch in target_batches:
        total = 0
        for key in sorted(batch):
            features = model.prepare_embedding_inputs(batch[key])
            mask = features["attention_mask"]
            total += int(mask.sum().item())
        target_valid_tokens.append(total)

    result = {
        "schema_version": 1,
        "purpose": "original optimizer step 4 numeric replay",
        "environment": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "model_path": str(config.model.model_path),
        },
        "config": {
            "max_length": int(config.model.max_length),
            "batch_size": int(config.batch_size),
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
        "snapshots": {
            "model_state_sha256_before_target": sha256_state(model_snapshot),
            "optimizer_state_sha256_before_target": sha256_state(
                optimizer_snapshot
            ),
            "cpu_rng_sha256": hashlib.sha256(
                repr(rng_snapshot["python"]).encode()
            ).hexdigest(),
            "torch_cpu_rng_sha256": hashlib.sha256(
                tensor_bytes(rng_snapshot["torch_cpu"])
            ).hexdigest(),
        },
        "warmup": warmup_results,
        "arms": arms,
        "input_alignment": {
            "native_negative_row_count": len(native_negative_rows),
            "candidate_negative_row_count": len(candidate_negative_rows),
            "matched_row_count": len(candidate_matches),
            "unmatched_row_count": len(unmatched),
            "signature_multiset_equal": len(unmatched) == 0
            and all(count == 0 for count in native_signature_counts.values()),
            "all_candidate_negative_masks_right_padded": all(
                row["row"]["mask_is_right_padded"]
                for row in candidate_negative_rows
            ),
            "duplicate_native_signature_count": sum(
                count - 1
                for count in native_signature_counts.values()
                if count > 1
            ),
            "matched_rows": [
                {
                    "micro": candidate["micro"],
                    "candidate_group_row": candidate["row"]["query"],
                    "query": candidate["row"]["query"],
                    "negative_slot": candidate["negative_slot"],
                    "valid_tokens": candidate["row"]["valid_tokens"],
                    "valid_token_ids_sha256": candidate["row"][
                        "valid_token_ids_sha256"
                    ],
                    "embedding_max_abs": comparison["max_abs"],
                    "embedding_relative_l2": comparison["relative_l2"],
                }
                for candidate, comparison in zip(
                    [match[0] for match in candidate_matches],
                    embedding_comparisons,
                    strict=True,
                )
            ],
        },
        "embedding_comparison": {
            "per_row": embedding_comparisons,
            "summary": summarize_tensor_comparison(embedding_comparisons),
        },
        "logits_comparison": {
            "labels_equal": labels_equal,
            "per_micro": logits_comparisons,
            "summary": summarize_tensor_comparison(logits_comparisons),
        },
        "gradient_comparison": {
            "candidate_vs_native": gradient_comparison,
            "native_repeat_vs_native": gradient_calibration,
            "per_tensor_candidate_vs_native": grad_items,
            "per_tensor_native_repeat_calibration": grad_calibration_items,
            "summary": summarize_tensor_comparison(grad_items),
            "calibration_summary": summarize_tensor_comparison(
                grad_calibration_items
            ),
        },
        "adamw_comparison": {
            "candidate_vs_native_delta": compare_tensors(
                torch.cat([value.reshape(-1) for _, value in sorted(native_delta.items())]),
                torch.cat([value.reshape(-1) for _, value in sorted(candidate_delta.items())]),
            ),
            "native_repeat_vs_native_delta": compare_tensors(
                torch.cat([value.reshape(-1) for _, value in sorted(native_delta.items())]),
                torch.cat([value.reshape(-1) for _, value in sorted(native_repeat_delta.items())]),
            ),
            "per_tensor_candidate_vs_native_delta": adamw_items,
            "per_tensor_native_repeat_calibration": adamw_calibration_items,
            "summary": summarize_tensor_comparison(adamw_items),
            "calibration_summary": summarize_tensor_comparison(
                adamw_calibration_items
            ),
            "post_adamw_candidate_vs_native": compare_tensors(
                torch.cat([value.reshape(-1) for _, value in sorted(native_after.items())]),
                torch.cat([value.reshape(-1) for _, value in sorted(candidate_after.items())]),
            ),
            "post_adamw_native_repeat_vs_native": compare_tensors(
                torch.cat([value.reshape(-1) for _, value in sorted(native_after.items())]),
                torch.cat([value.reshape(-1) for _, value in sorted(native_repeat_after.items())]),
            ),
        },
    }
    for name in (
        "post_adamw_candidate_vs_native",
        "post_adamw_native_repeat_vs_native",
    ):
        value = result["adamw_comparison"][name]
        if isinstance(value, list):
            result["adamw_comparison"][name + "_summary"] = (
                summarize_tensor_comparison(value)
            )
    result["tolerance_basis"] = (
        "same-snapshot native-repeat calibration is reported; no pass/fail "
        "threshold is asserted"
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

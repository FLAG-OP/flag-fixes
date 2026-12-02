#!/usr/bin/env python3
"""Replay one cropped optimizer step and compare native/candidate numerics."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import statistics
import sys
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
        "cpu": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["cpu"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def move_state_to_cpu(state):
    moved = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.detach().cpu().clone()
        elif isinstance(value, dict):
            moved[key] = move_state_to_cpu(value)
        elif isinstance(value, list):
            moved[key] = [
                value_item.detach().cpu().clone()
                if isinstance(value_item, torch.Tensor)
                else copy.deepcopy(value_item)
                for value_item in value
            ]
        else:
            moved[key] = copy.deepcopy(value)
    return moved


def fingerprint_features(features):
    if isinstance(features, torch.Tensor):
        return {
            "shape": list(features.shape),
            "sha256": hashlib.sha256(tensor_bytes(features)).hexdigest(),
        }
    return {
        key: {
            "shape": list(value.shape),
            "sha256": hashlib.sha256(tensor_bytes(value)).hexdigest(),
        }
        for key, value in features.items()
        if isinstance(value, torch.Tensor)
    }


def finite_report(state):
    nonfinite = []
    for key, value in state.items():
        if isinstance(value, torch.Tensor) and not bool(
            torch.isfinite(value.detach().cpu()).all()
        ):
            nonfinite.append(key)
    return nonfinite


def compare_states(reference, candidate, keys=None):
    items = []
    reference = reference if keys is None else {key: reference[key] for key in keys}
    for key in sorted(reference):
        left = reference[key].detach().cpu().float()
        right = candidate[key].detach().cpu().float()
        if left.shape != right.shape:
            raise RuntimeError(f"shape mismatch for {key}")
        diff = (left - right).abs()
        denominator = left.abs().max().clamp_min(1e-12)
        items.append(
            {
                "key": key,
                "shape": list(left.shape),
                "numel": left.numel(),
                "different": bool(torch.any(diff > 0)),
                "max_abs": float(diff.max()),
                "mean_abs": float(diff.mean()) if left.numel() else 0.0,
                "max_relative_to_ref_max": float(diff.max() / denominator),
                "nonfinite_left": bool(torch.any(~torch.isfinite(left))),
                "nonfinite_right": bool(torch.any(~torch.isfinite(right))),
            }
        )
    return items


def summarize_items(items):
    checked = items
    return {
        "tensor_count": len(items),
        "different_tensor_count": sum(item["different"] for item in checked),
        "max_abs": max((item["max_abs"] for item in checked), default=0.0),
        "max_relative_to_ref_max": max(
            (item["max_relative_to_ref_max"] for item in checked), default=0.0
        ),
        "nonfinite_tensor_count": sum(
            item["nonfinite_left"] or item["nonfinite_right"] for item in checked
        ),
        "worst_key": max(
            checked, key=lambda item: item["max_abs"], default=None
        )["key"]
        if checked
        else None,
    }


def run_arm(
    loss_module,
    model,
    optimizer,
    trainable,
    batches,
    mode,
    accum,
    device,
    dtype_name,
    temperature,
    max_grad_norm,
):
    os.environ.pop("FLAGSCALE_NEGATIVE_LENGTH_REGROUP", None)
    os.environ.pop("FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING", None)
    if mode == "candidate":
        os.environ["FLAGSCALE_NEGATIVE_LENGTH_REGROUP"] = "1"
        os.environ["FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING"] = "crop"

    captured = []
    current_record = {
        "micro_batch": None,
        "model_calls": [],
        "prepared": [],
        "cross_entropy": None,
    }
    original_cross_entropy = loss_module.F.cross_entropy
    original_prepared = loss_module._embedding_from_prepared
    forward_calls = []

    def cross_entropy_proxy(input, target, *args, **kwargs):
        current_record["cross_entropy"] = {
            "logits_sha256": hashlib.sha256(
                tensor_bytes(input.detach())
            ).hexdigest(),
            "logits_shape": list(input.shape),
            "logits_max_abs": float(input.detach().abs().max()),
            "logits_nonfinite": bool(
                torch.any(~torch.isfinite(input.detach()))
            ),
            "labels": target.detach().cpu().tolist(),
        }
        return original_cross_entropy(input, target, *args, **kwargs)

    def prepared_proxy(current_model, features, current_device):
        output = original_prepared(current_model, features, current_device)
        current_record["prepared"].append(
            {
                "input": fingerprint_features(features),
                "embedding": fingerprint_features(output),
                "row_input_signatures": [
                    {
                        "full_width": int(row_ids.shape[0]),
                        "valid_tokens": int(row_mask.sum().item()),
                        "valid_token_ids_sha256": hashlib.sha256(
                            tensor_bytes(row_ids[row_mask.bool()])
                        ).hexdigest(),
                        "attention_mask_sha256": hashlib.sha256(
                            tensor_bytes(row_mask)
                        ).hexdigest(),
                    }
                    for row_ids, row_mask in zip(
                        features["input_ids"],
                        features["attention_mask"],
                        strict=True,
                    )
                ],
            }
        )
        return output

    def forward_hook(module, features, output):
        nonlocal current_record
        if isinstance(features, tuple):
            features = features[0]
        if isinstance(output, dict) and "sentence_embedding" in output:
            embedding = output["sentence_embedding"]
        else:
            embedding = output
        record = {
                "input": fingerprint_features(features),
                "row_input_signatures": [
                    {
                        "full_width": int(row_ids.shape[0]),
                        "valid_tokens": int(row_mask.sum().item()),
                        "valid_token_ids_sha256": hashlib.sha256(
                            tensor_bytes(row_ids[row_mask.bool()])
                        ).hexdigest(),
                        "mask_is_right_padded": bool(
                            torch.equal(
                                row_mask,
                                (
                                torch.arange(
                                    row_mask.shape[0], device=row_mask.device
                                )
                                < row_mask.sum()
                                ).to(row_mask.dtype),
                            )
                        ),
                    }
                    for row_ids, row_mask in zip(
                        features["input_ids"],
                        features["attention_mask"],
                        strict=True,
                    )
                ],
                "embedding_rows_sha256": hashlib.sha256(
                    tensor_bytes(embedding.detach())
                ).hexdigest(),
                "embedding_rows_max_abs": float(
                    embedding.detach().abs().max()
                ),
        }
        forward_calls.append(record)
        current_record["model_calls"].append(record)

    loss_module.F.cross_entropy = cross_entropy_proxy
    loss_module._embedding_from_prepared = prepared_proxy
    forward_handle = model.register_forward_hook(forward_hook)
    try:
        micro_losses = []
        for micro_index, batch in enumerate(batches):
            current_record = {
                "micro_batch": micro_index,
                "model_calls": [],
                "prepared": [],
                "cross_entropy": None,
            }
            captured.append(current_record)
            torch.cuda.synchronize(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=True
            ):
                loss = loss_module.embedding_loss(
                    model, batch, device, temperature
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in {mode}")
            micro_losses.append(float(loss.detach()))
            (loss / accum).backward()
        pre_clip_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        post_clip_norm = torch.norm(
            torch.stack(
                [
                    parameter.grad.norm()
                    for parameter in trainable
                    if parameter.grad is not None
                ]
            )
        )
        before_parameters = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        optimizer.step()
        torch.cuda.synchronize(device)
        after_parameters = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        before_cpu = {key: value.cpu() for key, value in before_parameters.items()}
        update_items = compare_states(before_cpu, after_parameters)
        grads = {
            key: parameter.grad.detach().cpu().clone()
            for key, parameter in model.named_parameters()
            if parameter.grad is not None
        }
    finally:
        loss_module.F.cross_entropy = original_cross_entropy
        loss_module._embedding_from_prepared = original_prepared
        forward_handle.remove()

    return {
        "mode": mode,
        "micro_losses": micro_losses,
        "micro_records": captured,
        "pre_clip_grad_norm": float(pre_clip_norm.detach()),
        "post_clip_grad_norm": float(post_clip_norm.detach()),
        "grad_sha256": sha256_state(grads),
        "before_param_sha256": sha256_state(before_cpu),
        "after_param_sha256": sha256_state(after_parameters),
        "param_update": update_items,
        "param_update_summary": summarize_items(update_items),
        "nonfinite_gradients": finite_report(grads),
        "nonfinite_parameters": finite_report(after_parameters),
        "_grads": grads,
        "_param_before": before_cpu,
        "_param_after": after_parameters,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", required=True)
    parser.add_argument("--device", type=int, default=6)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    loss_module = load_loss_module()
    from flagscale.models.retrieval import build_retrieval_model
    from flagscale.train.datasets.retrieval import build_split_loaders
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

    dropout_config = copy.deepcopy(config)
    dropout_config.model.hidden_dropout_prob = 0.0
    dropout_config.model.attention_probs_dropout_prob = 0.0
    model, processor = build_retrieval_model(
        str(config.model.model_type), dropout_config.model, device
    )
    model.train()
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
    needed = args.step + args.accum
    all_batches = [next(stream) for _ in range(needed)]
    batches = all_batches[args.step : args.step + args.accum]

    dtype_name = str(config.model.torch_dtype)
    with autocast_context(device, dtype_name):
        warmup_loss = loss_module.embedding_loss(
            model, batches[0], device, float(config.temperature)
        )
    (warmup_loss / args.accum).backward()
    torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    model_snapshot = move_state_to_cpu(model.state_dict())
    optimizer_snapshot = move_state_to_cpu(optimizer.state_dict())
    rng_snapshot = capture_rng()

    arms = {}
    for mode in ("native", "native_repeat", "candidate"):
        model.load_state_dict(model_snapshot)
        optimizer.load_state_dict(optimizer_snapshot)
        optimizer.zero_grad(set_to_none=True)
        restore_rng(rng_snapshot)
        arms[mode] = run_arm(
            loss_module,
            model,
            optimizer,
            trainable,
            batches,
            mode,
            args.accum,
            device,
            dtype_name,
            float(config.temperature),
            args.max_grad_norm,
        )

    # The run_arm records hashes but not full gradients to limit memory; repeat
    # calibration therefore uses scalar norms/losses and parameter updates.
    candidate_vs_native_repeat = {
        "micro_losses_equal": arms["candidate"]["micro_losses"]
        == arms["native_repeat"]["micro_losses"],
        "micro_losses_max_abs": max(
            abs(left - right)
            for left, right in zip(
                arms["candidate"]["micro_losses"],
                arms["native_repeat"]["micro_losses"],
            )
        ),
        "pre_clip_norm_delta": arms["candidate"]["pre_clip_grad_norm"]
        - arms["native_repeat"]["pre_clip_grad_norm"],
        "post_clip_norm_delta": arms["candidate"]["post_clip_grad_norm"]
        - arms["native_repeat"]["post_clip_grad_norm"],
        "param_update_comparison": compare_states(
            {
                item["key"]: torch.tensor(item["max_abs"])
                for item in arms["native_repeat"]["param_update"]
            },
            {
                item["key"]: torch.tensor(item["max_abs"])
                for item in arms["candidate"]["param_update"]
            },
        ),
    }
    def negative_rows(arm):
        rows = []
        for record in arm["micro_records"]:
            calls = record["model_calls"]
            rows.extend(calls[2:5])
        return rows

    native_negative_rows = negative_rows(arms["native"])
    candidate_negative_rows = negative_rows(arms["candidate"])

    native_negative_signatures = [
        {
            "valid_tokens": row_signature["valid_tokens"],
            "valid_token_ids_sha256": row_signature[
                "valid_token_ids_sha256"
            ],
        }
        for call in native_negative_rows
        for row_signature in call["row_input_signatures"]
    ]
    candidate_negative_signatures = [
        {
            "valid_tokens": row_signature["valid_tokens"],
            "valid_token_ids_sha256": row_signature[
                "valid_token_ids_sha256"
            ],
        }
        for call in candidate_negative_rows
        for row_signature in call["row_input_signatures"]
    ]
    restored_input_comparison = {
        "native_negative_row_count": len(native_negative_signatures),
        "candidate_negative_row_count": len(candidate_negative_signatures),
        "multiset_equal": sorted(
            map(json.dumps, native_negative_signatures), key=str
        )
        == sorted(map(json.dumps, candidate_negative_signatures), key=str),
        "all_candidate_masks_right_padded": all(
            row_signature["mask_is_right_padded"]
            for call in candidate_negative_rows
            for row_signature in call["row_input_signatures"]
        ),
        "native_rows": native_negative_signatures,
        "candidate_rows": candidate_negative_signatures,
    }
    labels_equal = all(
        native["cross_entropy"]["labels"] == candidate["cross_entropy"]["labels"]
        for native, candidate in zip(
            arms["native"]["micro_records"],
            arms["candidate"]["micro_records"],
            strict=True,
        )
    )
    candidate_vs_native = {
        "labels_equal": labels_equal,
        "micro_losses_equal": arms["candidate"]["micro_losses"]
        == arms["native"]["micro_losses"],
        "micro_losses_max_abs": max(
            abs(left - right)
            for left, right in zip(
                arms["candidate"]["micro_losses"],
                arms["native"]["micro_losses"],
            )
        ),
        "pre_clip_norm_delta": arms["candidate"]["pre_clip_grad_norm"]
        - arms["native"]["pre_clip_grad_norm"],
        "post_clip_norm_delta": arms["candidate"]["post_clip_grad_norm"]
        - arms["native"]["post_clip_grad_norm"],
        "param_update_comparison": compare_states(
            {
                item["key"]: torch.tensor(item["max_abs"])
                for item in arms["native"]["param_update"]
            },
            {
                item["key"]: torch.tensor(item["max_abs"])
                for item in arms["candidate"]["param_update"]
            },
        ),
    }

    for mode, arm in arms.items():
        arm["param_update_summary"] = summarize_items(arm["param_update"])
        grads = arm.pop("_grads")
        param_before = arm.pop("_param_before")
        param_after = arm.pop("_param_after")
        if mode == "native":
            native_grads = grads
            native_param_after = param_after
        elif mode == "native_repeat":
            native_repeat_grads = grads
            native_repeat_param_after = param_after
        else:
            candidate_grads = grads
            candidate_param_after = param_after
    candidate_vs_native["param_update_summary"] = summarize_items(
        candidate_vs_native["param_update_comparison"]
    )
    candidate_vs_native_repeat["param_update_summary"] = summarize_items(
        candidate_vs_native_repeat["param_update_comparison"]
    )

    result = {
        "schema_version": 1,
        "purpose": "one cropped 512-token optimizer-step numeric replay",
        "environment": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "candidate_source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "model_path": str(config.model.model_path),
        },
        "config": {
            "max_length": int(config.model.max_length),
            "batch_size": int(config.batch_size),
            "gradient_accumulation_steps": args.accum,
            "step_index": args.step,
            "dropout": 0.0,
            "dtype": dtype_name,
            "temperature": float(config.temperature),
            "max_grad_norm": args.max_grad_norm,
            "optimizer": "AdamW from flagscale.train.train_retrieval",
        },
        "snapshots": {
            "model_state_sha256": sha256_state(model_snapshot),
            "optimizer_state_sha256": sha256_state(optimizer_snapshot),
            "cpu_rng_state_sha256": hashlib.sha256(
                repr(rng_snapshot["cpu"]).encode()
            ).hexdigest(),
            "torch_cpu_rng_sha256": hashlib.sha256(
                tensor_bytes(rng_snapshot["torch_cpu"])
            ).hexdigest(),
        },
        "arms": arms,
        "comparisons": {
            "candidate_vs_native": candidate_vs_native,
            "candidate_vs_native_repeat_calibration": candidate_vs_native_repeat,
            "candidate_vs_native_grads": compare_states(
                native_grads, candidate_grads
            ),
            "native_repeat_vs_native_grads": compare_states(
                native_grads, native_repeat_grads
            ),
            "candidate_vs_native_post_adamw_parameters": compare_states(
                native_param_after, candidate_param_after
            ),
            "native_repeat_vs_native_post_adamw_parameters": compare_states(
                native_param_after, native_repeat_param_after
            ),
        },
    }
    for name in (
        "candidate_vs_native_grads",
        "native_repeat_vs_native_grads",
        "candidate_vs_native_post_adamw_parameters",
        "native_repeat_vs_native_post_adamw_parameters",
    ):
        result["comparisons"][name + "_summary"] = summarize_items(
            result["comparisons"][name]
        )
    result["restored_input_comparison"] = restored_input_comparison
    result["tolerance_basis"] = (
        "same-snapshot native repeat calibration; record observed maxima, "
        "no pass/fail threshold is claimed"
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

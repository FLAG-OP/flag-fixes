#!/usr/bin/env python3
"""Benchmark one complete optimizer update from the original retrieval entry."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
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


def tensor_sha256(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def summarize(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", required=True)
    parser.add_argument("--mode", choices=["legacy", "regroup_full", "regroup_crop"], required=True)
    parser.add_argument("--device", type=int, default=6)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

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
    device_name = f"cuda:{args.device}"
    os.environ.setdefault("FLAGSCALE_DEVICE", "cuda")
    _, _, device, _ = init_distributed(OmegaConf.create({"device_type": "cuda"}))
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    model, processor = build_retrieval_model(
        str(config.model.model_type), config.model, device
    )
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = build_optimizer(config.optimizer, trainable, allow_adafactor=False)

    train_loader, _, _ = build_split_loaders(
        str(config.task),
        config.data,
        int(config.batch_size),
        pin_memory=False,
        seed=int(config.seed),
    )
    micro_batches = []
    for batch in train_loader:
        micro_batches.append(batch)
        if len(micro_batches) == int(config.gradient_accumulation_steps):
            break
    if len(micro_batches) != int(config.gradient_accumulation_steps):
        raise RuntimeError("not enough micro batches")

    fingerprints = []
    for index, batch in enumerate(micro_batches):
        features = model.prepare_embedding_inputs(
            [text for key in sorted(batch) for text in batch[key]]
        )
        mask = features["attention_mask"]
        fingerprints.append(
            {
                "micro_batch": index,
                "rows": len(batch["anchor"]),
                "valid_tokens": int(mask.sum().item()),
                "padded_positions": int(mask.numel()),
                "attention_mask_sha256": tensor_sha256(mask),
                "token_ids_sha256": tensor_sha256(features["input_ids"]),
                "text_sha256": hashlib.sha256(
                    "\x00".join(
                        text
                        for key in sorted(batch)
                        for text in batch[key]
                    ).encode()
                ).hexdigest(),
            }
        )

    mode_environment = {
        "legacy": (None, None),
        "regroup_full": ("1", "global"),
        "regroup_crop": ("1", "crop"),
    }
    flag, padding = mode_environment[args.mode]
    if flag is None:
        os.environ.pop("FLAGSCALE_NEGATIVE_LENGTH_REGROUP", None)
        os.environ.pop("FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING", None)
    else:
        os.environ["FLAGSCALE_NEGATIVE_LENGTH_REGROUP"] = flag
        os.environ["FLAGSCALE_NEGATIVE_LENGTH_REGROUP_PADDING"] = padding

    def update(warmup: bool) -> dict:
        micro_rows = []
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        update_started = time.perf_counter()
        for micro_index, batch in enumerate(micro_batches):
            torch.cuda.synchronize(device)
            micro_started = time.perf_counter()
            with autocast_context(device, str(config.model.torch_dtype)):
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
            backward_started = time.perf_counter()
            (loss / len(micro_batches)).backward()
            torch.cuda.synchronize(device)
            micro_finished = time.perf_counter()
            micro_rows.append(
                {
                    "micro_batch": micro_index,
                    "loss": float(loss.detach()),
                    "forward_ms": (backward_started - micro_started) * 1000,
                    "backward_ms": (micro_finished - backward_started) * 1000,
                    "micro_ms": (micro_finished - micro_started) * 1000,
                }
            )
        clip_started = time.perf_counter()
        max_grad_norm = float(config.optimizer.max_grad_norm or 0)
        if max_grad_norm > 0:
            pre_clip_norm = torch.nn.utils.clip_grad_norm_(
                trainable, max_grad_norm
            )
        else:
            pre_clip_norm = torch.tensor(float("nan"))
        optimizer.step()
        torch.cuda.synchronize(device)
        update_finished = time.perf_counter()
        return {
            "warmup": warmup,
            "update_ms": (update_finished - update_started) * 1000,
            "forward_ms": sum(row["forward_ms"] for row in micro_rows),
            "backward_ms": sum(row["backward_ms"] for row in micro_rows),
            "clip_optimizer_ms": (update_finished - clip_started) * 1000,
            "pre_clip_grad_norm": float(pre_clip_norm.detach()),
            "micro_batches": micro_rows,
        }

    for _ in range(args.warmups):
        update(warmup=True)
    rounds = []
    for _ in range(args.rounds):
        rounds.append(update(warmup=False))

    valid_tokens = sum(row["valid_tokens"] for row in fingerprints)
    result = {
        "mode": args.mode,
        "device": device_name,
        "device_name": torch.cuda.get_device_name(device),
        "conf": str(Path(args.conf).resolve()),
        "task": str(config.task),
        "model": str(config.model.model_path),
        "data": str(config.data.path),
        "max_length": int(config.model.max_length),
        "batch_size": int(config.batch_size),
        "gradient_accumulation_steps": int(config.gradient_accumulation_steps),
        "optimizer_steps": 1,
        "micro_batches": len(micro_batches),
        "seed": int(config.seed),
        "dtype": str(config.model.torch_dtype),
        "dropout": float(config.model.get("dropout", 0.1)),
        "warmup_updates": args.warmups,
        "timed_updates": args.rounds,
        "valid_tokens": valid_tokens,
        "input_fingerprints": fingerprints,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "rounds": rounds,
        "update_ms": summarize([row["update_ms"] for row in rounds]),
        "forward_ms": summarize([row["forward_ms"] for row in rounds]),
        "backward_ms": summarize([row["backward_ms"] for row in rounds]),
        "clip_optimizer_ms": summarize(
            [row["clip_optimizer_ms"] for row in rounds]
        ),
        "effective_tokens_per_s": valid_tokens / statistics.fmean(
            [row["update_ms"] for row in rounds]
        ) * 1000,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

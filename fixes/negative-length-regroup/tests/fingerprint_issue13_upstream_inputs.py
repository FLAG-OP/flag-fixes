#!/usr/bin/env python3
"""Fingerprint upstream issue13 measured steps without running the model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from flagscale.train.datasets.retrieval import build_split_loaders


def tensor_sha256(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--skip", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = OmegaConf.load(args.conf)
    loaders = build_split_loaders(
        str(config.task),
        config.data,
        int(config.batch_size),
        pin_memory=False,
        seed=int(config.seed),
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(config.model.model_path), local_files_only=True
    )
    stream = iter(loaders[0])
    steps = []
    for step in range(args.skip + args.steps):
        micro_batches = [next(stream) for _ in range(config.gradient_accumulation_steps)]
        if step < args.skip:
            continue
        micro_records = []
        for micro_index, batch in enumerate(micro_batches):
            groups = {}
            for key in sorted(batch):
                texts = list(batch[key])
                encoded = tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=int(config.model.max_length),
                )
                token_ids = encoded["input_ids"]
                mask = encoded["attention_mask"]
                groups[key] = {
                    "row_count": len(texts),
                    "text_sha256": hashlib.sha256(
                        "\x00".join(texts).encode()
                    ).hexdigest(),
                    "token_ids_sha256": tensor_sha256(
                        torch.tensor(token_ids)
                    ),
                    "attention_mask_sha256": tensor_sha256(
                        torch.tensor(mask)
                    ),
                    "valid_tokens": sum(
                        sum(int(value) for value in row) for row in mask
                    ),
                    "padded_positions": sum(len(row) for row in mask),
                }
            micro_records.append(
                {
                    "micro_batch": micro_index,
                    "groups": groups,
                    "valid_tokens": sum(
                        group["valid_tokens"] for group in groups.values()
                    ),
                    "padded_positions": sum(
                        group["padded_positions"] for group in groups.values()
                    ),
                }
            )
        steps.append(
            {
                "step": step,
                "micro_batches": micro_records,
                "valid_tokens": sum(
                    record["valid_tokens"] for record in micro_records
                ),
                "padded_positions": sum(
                    record["padded_positions"] for record in micro_records
                ),
            }
        )
    result = {
        "schema_version": 1,
        "conf": str(Path(args.conf).resolve()),
        "seed": int(config.seed),
        "max_length": int(config.model.max_length),
        "batch_size": int(config.batch_size),
        "gradient_accumulation_steps": int(config.gradient_accumulation_steps),
        "skip": args.skip,
        "steps": args.steps,
        "method": "texts and tokenized IDs/masks were captured after the measured wall-clock window; token IDs and masks are hashed in original sample order",
        "steps": steps,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

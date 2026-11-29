#!/usr/bin/env python3
"""Compute padding work for the archived negative-length-regroup A/B rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def summarize_lengths(
    lengths: list[int], group_size: int, global_padding: bool = False
) -> dict:
    groups = [
        lengths[start : start + group_size]
        for start in range(0, len(lengths), group_size)
    ]
    if global_padding:
        padded_lengths = [max(lengths)] * len(groups)
    else:
        padded_lengths = [max(group) for group in groups]
    return {
        "group_count": len(groups),
        "group_size": group_size,
        "token_lengths": lengths,
        "padded_lengths": padded_lengths,
        "groups": groups,
        "sum_b_times_l": sum(
            len(group) * padded_length
            for group, padded_length in zip(groups, padded_lengths, strict=True)
        ),
        "sum_b_times_l_squared": sum(
            len(group) * padded_length * padded_length
            for group, padded_length in zip(groups, padded_lengths, strict=True)
        ),
    }


def _delta(legacy: dict, candidate: dict) -> dict:
    return {
        "sum_b_times_l": candidate["sum_b_times_l"] - legacy["sum_b_times_l"],
        "sum_b_times_l_ratio": candidate["sum_b_times_l"] / legacy["sum_b_times_l"],
        "sum_b_times_l_squared": candidate["sum_b_times_l_squared"]
        - legacy["sum_b_times_l_squared"],
        "sum_b_times_l_squared_ratio": candidate["sum_b_times_l_squared"]
        / legacy["sum_b_times_l_squared"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    benchmark = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    rows = int(benchmark["rows"])
    negatives = int(benchmark["negatives"])
    max_length = int(benchmark["max_length"])
    indices = benchmark["row_indices"]
    if len(indices) != rows:
        raise SystemExit("benchmark row_indices does not match rows")

    columns = ["anchor", "positive"] + [
        f"negative_{index}" for index in range(1, negatives + 1)
    ]
    table = pq.read_table(args.data, columns=columns)
    table_rows = table.take(indices).to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    token_lengths: dict[str, list[int]] = {}
    for column in columns:
        encoded = tokenizer(
            [row[column] for row in table_rows],
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        token_lengths[column] = [
            sum(int(value) for value in attention_mask)
            for attention_mask in encoded["attention_mask"]
        ]

    negative_keys = [f"negative_{index}" for index in range(1, negatives + 1)]
    legacy_order = list(range(rows * negatives))
    legacy_lengths = [
        length
        for key in negative_keys
        for length in token_lengths[key]
    ]
    regrouped = sorted(
        legacy_order,
        key=lambda index: (-legacy_lengths[index], index),
    )
    regrouped_lengths = [legacy_lengths[index] for index in regrouped]
    legacy = summarize_lengths(legacy_lengths, rows)
    regroup_full = summarize_lengths(
        regrouped_lengths, rows, global_padding=True
    )
    regroup_crop = summarize_lengths(regrouped_lengths, rows)
    result = {
        "model": str(Path(args.model).resolve()),
        "data": str(Path(args.data).resolve()),
        "benchmark": str(Path(args.benchmark).resolve()),
        "rows": rows,
        "negatives": negatives,
        "max_length": max_length,
        "row_indices": indices,
        "anchor_positive_token_lengths": {
            key: token_lengths[key] for key in ("anchor", "positive")
        },
        "legacy": legacy,
        "regroup_full": regroup_full,
        "regroup_crop": regroup_crop,
        "regroup": regroup_crop,
        "delta_regroup_full_minus_legacy": _delta(legacy, regroup_full),
        "delta_regroup_crop_minus_legacy": _delta(legacy, regroup_crop),
        "delta_regroup_minus_legacy": _delta(legacy, regroup_crop),
    }
    Path(args.output).write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Measure tokenization time and text repetition in the first training epoch."""
import argparse
import time
from collections import Counter

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default="/workspace/FlagScale")
    ap.add_argument("--micro-batches", type=int, default=60)
    a = ap.parse_args()

    import sys
    sys.path.insert(0, "/workspace/evidence")
    from bge_numerics_common import setup, build
    from flagscale.models.retrieval import unwrap_model

    dev, _p, _g = setup(a.tree, "cuda", None, 42)
    B = build("/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml", dev)
    processor = unwrap_model(B["model"])
    loader = iter(B["loaders"][0])
    total_s = 0.0
    per_field = Counter()
    keys = Counter()
    counts = Counter()
    for i in range(a.micro_batches):
        batch = next(loader)
        for field in sorted(batch):
            texts = list(batch[field])
            t0 = time.perf_counter()
            processor.prepare_embedding_inputs(texts)
            dt = time.perf_counter() - t0
            total_s += dt
            per_field[field] += dt
            keys[tuple(texts)] += 1
            counts[field] += len(texts)
        if (i + 1) % 10 == 0:
            print(f"micro {i+1}: tokenize_total={total_s:.3f}s", flush=True)
    n = a.micro_batches
    print(f"micro_batches={n} tokenize_total_s={total_s:.3f} mean_ms_per_micro={total_s/n*1000:.2f} "
          f"mean_ms_per_step(accum4)={total_s/(n/4)*1000:.2f}")
    print("per_field_ms", {k: round(v * 1000, 2) for k, v in per_field.items()})
    print("texts", dict(counts))
    print(f"unique_text_tuples={len(keys)} / {n} micro_batches; repeated_tuples={sum(1 for v in keys.values() if v > 1)}")
    top = keys.most_common(5)
    print("top repeats", [(v, [t[:20] for t in k]) for k, v in top])


if __name__ == "__main__":
    main()

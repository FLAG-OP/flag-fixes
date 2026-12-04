#!/usr/bin/env python3
"""Fixed-validation retrieval metrics for issue #9 quality checks.

Encodes the fixed validation split through the trainer's own embedding path and ranks every anchor
against the candidates in its batch (its positive plus all hard negatives, and the other anchors'
positives as in-batch negatives).  Reports MRR, Recall@1/5/10 and nDCG@10 over all queries.  The
candidate pool and order are fixed by the validation split, so two runs are comparable.

    python3 numerics_retrieval_eval.py --label base --out DIR
    python3 numerics_retrieval_eval.py --label native30 --final results/.../native/final.pt --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def digest_texts(texts: list[str]) -> str:
    h = hashlib.sha256()
    for text in texts:
        h.update(str(text).encode("utf-8")); h.update(b"\n")
    return h.hexdigest()[:16]


def digest_params(state: dict) -> str:
    h = hashlib.sha256()
    for name, tensor in zip(state["names"], state["params"]):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def metrics_for_batch(anchors: torch.Tensor, candidates: torch.Tensor, positive_index: list[int]) -> dict:
    scores = anchors @ candidates.T
    if not bool(torch.isfinite(scores).all()):
        raise FloatingPointError("non-finite retrieval scores")
    ranks = []
    for i, pos in enumerate(positive_index):
        order = torch.argsort(scores[i], descending=True).tolist()
        ranks.append(order.index(pos) + 1)
    n = len(ranks)
    return {"queries": n, "mrr": sum(1.0 / r for r in ranks) / n,
            "recall@1": sum(r <= 1 for r in ranks) / n,
            "recall@5": sum(r <= 5 for r in ranks) / n,
            "recall@10": sum(r <= 10 for r in ranks) / n,
            "ndcg@10": sum((1.0 / math.log2(r + 1)) if r <= 10 else 0.0 for r in ranks) / n,
            "ranks": ranks}


def main() -> int:
    from bge_numerics_common import build, env_snapshot, setup
    from flagscale.train.losses.retrieval import embedding_batch
    from flagscale.train.train_retrieval import autocast_context

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--final", default=None, help="final.pt from numerics_trajectory.py (optional)")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--flaggems-include", default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    dev, platform, gems_enabled = setup(a.flagscale_root, "cuda", a.flaggems_include, a.seed)
    B = build(a.conf, dev)
    cfg, model, processor = B["cfg"], B["model"], B["processor"]
    dtype_name = str(cfg.model.get("torch_dtype", "bf16"))
    temperature = float(cfg.temperature)
    loaded = None
    if a.final:
        state = torch.load(a.final, map_location="cpu", weights_only=False, mmap=True)
        params = {n: p.to(dev) for n, p in zip(state["names"], state["params"])}
        missing, unexpected = model.load_state_dict(params, strict=False)
        loaded = {"file": a.final, "params": len(params), "missing": len(missing), "unexpected": len(unexpected),
                  "seed": state.get("meta", {}).get("seed"), "steps": state.get("meta", {}).get("steps"),
                  "checkpoint_sha16": digest_params(state)}
        print(f"loaded {a.final}: {len(params)} params, missing {len(missing)}, unexpected {len(unexpected)}", flush=True)
    model.eval()
    loader = B["loaders"][1]
    totals = {"queries": 0, "mrr": 0.0, "recall@1": 0.0, "recall@5": 0.0, "recall@10": 0.0, "ndcg@10": 0.0}
    batches = []
    all_anchors, all_positives, all_negatives = [], [], []
    anchor_texts, candidate_texts = [], []
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if a.max_batches is not None and bi >= a.max_batches:
                break
            with autocast_context(dev, dtype_name):
                anchors = embedding_batch(model, batch["anchor"], dev)
                positives = embedding_batch(model, batch["positive"], dev)
                neg_keys = sorted(k for k in batch if k.startswith("negative"))
                negatives = [embedding_batch(model, batch[k], dev) for k in neg_keys]
            for name, tensor in (("anchor", anchors), ("positive", positives), *[(k, v) for k, v in zip(neg_keys, negatives)]):
                if not bool(torch.isfinite(tensor).all()):
                    raise FloatingPointError(f"non-finite embedding in batch {bi} field {name}")
            candidates = torch.cat([positives, *negatives], dim=0)
            anchor_texts.extend(list(batch["anchor"]))
            candidate_texts.extend(list(batch["positive"]))
            for key in neg_keys:
                candidate_texts.extend(list(batch[key]))
            a_cpu, p_cpu = anchors.float().cpu(), positives.float().cpu()
            n_cpu = torch.cat([n.float().cpu() for n in negatives], dim=0) if negatives else torch.empty(0)
            all_anchors.append(a_cpu); all_positives.append(p_cpu); all_negatives.append(n_cpu)
            m = metrics_for_batch(a_cpu, candidates.float().cpu(), list(range(anchors.shape[0])))
            batches.append({"batch": bi, "fields": ["positive", *neg_keys], **m})
            for key in totals:
                totals[key] += m[key] if key == "queries" else m[key] * m["queries"]
            print(f"batch {bi}: q={m['queries']} MRR {m['mrr']:.4f} R@1 {m['recall@1']:.4f} nDCG@10 {m['ndcg@10']:.4f}", flush=True)
    if totals["queries"] == 0:
        raise SystemExit("validation split produced no batches")
    for key in ("mrr", "recall@1", "recall@5", "recall@10", "ndcg@10"):
        totals[key] /= totals["queries"]
    global_metrics = None
    if all_anchors and all_positives:
        pool = torch.cat(all_positives + all_negatives, dim=0)
        full = metrics_for_batch(torch.cat(all_anchors, dim=0), pool, list(range(sum(x.shape[0] for x in all_positives))))
        global_metrics = {k: v for k, v in full.items() if k != "ranks"}
        global_ranks = full["ranks"]
        print(f"global pool {pool.shape[0]} candidates: MRR {global_metrics['mrr']:.6f} "
              f"R@1 {global_metrics['recall@1']:.6f} R@5 {global_metrics['recall@5']:.6f} "
              f"R@10 {global_metrics['recall@10']:.6f} nDCG@10 {global_metrics['ndcg@10']:.6f}", flush=True)
    result = {"label": a.label, "loaded": loaded, "gems_enabled": bool(gems_enabled),
              "env_snapshot": env_snapshot(), "validation_batches": len(batches),
              "queries": totals["queries"], "metrics": {k: totals[k] for k in ("mrr", "recall@1", "recall@5", "recall@10", "ndcg@10")},
              "global_metrics": global_metrics,
              "global_candidates": int(sum(x.shape[0] for x in all_positives) + sum(x.shape[0] for x in all_negatives)),
              "global_ranks": global_ranks if global_metrics is not None else None,
              "query_order_sha16": digest_texts(anchor_texts),
              "candidate_order_sha16": digest_texts(candidate_texts),
              "nonfinite": 0, "batches": batches}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.label}.json")
    json.dump(result, open(path, "w"), indent=1)
    print(f"{a.label}: {totals['queries']} queries MRR {totals['mrr']:.6f} R@1 {totals['recall@1']:.6f} "
          f"R@5 {totals['recall@5']:.6f} R@10 {totals['recall@10']:.6f} nDCG@10 {totals['ndcg@10']:.6f} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

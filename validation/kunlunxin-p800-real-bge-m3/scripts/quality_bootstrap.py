#!/usr/bin/env python3
"""Paired bootstrap over the archived global per-query ranks (quality-v1).

Reads the same `global_ranks` arrays that numerics_quality_accept.py validates, verifies that all
files share the query-order digest, and reports paired MRR / nDCG@10 differences with a seeded
bootstrap confidence interval.  No interval is reported without archived per-query ranks.

    python3 quality_bootstrap.py --quality-dir results-clean/numerics-2026-12-03-quality-300step \
        --seeds s42,s43,s44 --configs gemm,gelu,all --tag 300 --out bootstrap.json
"""
from __future__ import annotations
import argparse, json, math, os, random, statistics


def rr(ranks):
    return [1.0 / r for r in ranks]


def ndcg(ranks):
    return [(1.0 / math.log2(r + 1)) if r <= 10 else 0.0 for r in ranks]


def load(path):
    d = json.load(open(path))
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality-dir", required=True); ap.add_argument("--seeds", default="s42,s43,s44")
    ap.add_argument("--configs", default="gemm,gelu,all"); ap.add_argument("--tag", default="300")
    ap.add_argument("--reps", type=int, default=10000); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    random.seed(0)
    seeds = [s.strip() for s in a.seeds.split(",") if s.strip()]
    configs = [c.strip() for c in a.configs.split(",") if c.strip()]
    out = {"reps": a.reps, "seed": 0, "checks": []}
    for seed in seeds:
        nd = load(os.path.join(a.quality_dir, f"{seed}_{a.tag}_native.json"))
        nr = nd["global_ranks"]; nrr, nn = rr(nr), ndcg(nr)
        qdigest = nd["query_order_sha16"]
        for cfg in configs:
            cd = load(os.path.join(a.quality_dir, f"{seed}_{a.tag}_{cfg}.json"))
            if cd.get("query_order_sha16") != qdigest:
                raise SystemExit(f"{seed}/{cfg}: query order digest differs")
            cr = cd["global_ranks"]
            if len(cr) != len(nr):
                raise SystemExit(f"{seed}/{cfg}: query count differs")
            crr, cn = rr(cr), ndcg(cr)
            entry = {"seed": seed, "config": cfg, "queries": len(nr),
                     "changed_queries": sum(x != y for x, y in zip(cr, nr))}
            for name, cand, base in (("mrr", crr, nrr), ("ndcg@10", cn, nn)):
                diffs = [x - y for x, y in zip(cand, base)]
                mean = statistics.mean(diffs)
                boot = []
                for _ in range(a.reps):
                    boot.append(statistics.mean(diffs[random.randrange(len(diffs))] for _ in diffs))
                boot.sort()
                entry[name] = {"delta": mean, "ci95": [boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]]}
            out["checks"].append(entry)
            print(f"{seed}/{cfg}: MRR {entry['mrr']['delta']:+.6f} CI {entry['mrr']['ci95']} | "
                  f"nDCG {entry['ndcg@10']['delta']:+.6f} CI {entry['ndcg@10']['ci95']} | changed {entry['changed_queries']}/{entry['queries']}")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()

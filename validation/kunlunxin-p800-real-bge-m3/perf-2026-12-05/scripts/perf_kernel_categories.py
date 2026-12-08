#!/usr/bin/env python3
"""Aggregate a perf_profile_step.py JSON into kernel categories.

The profile keeps the top kernel rows plus the total; coverage is reported so
the table is not mistaken for a complete kernel census.
"""
import argparse
import json
import re

CATS = [
    ("gelu", re.compile(r"gelu", re.I)),
    ("gemm", re.compile(r"fc_bf|fc_fp|matmul|gemm|xblas", re.I)),
    ("cast_transpose", re.compile(r"cast_te|cluster_cast|transpose|copy_|_copy", re.I)),
    ("attention", re.compile(r"flash_attn|flash_attention|sdpa|attention", re.I)),
    ("layernorm", re.compile(r"layer_?norm", re.I)),
    ("reduce", re.compile(r"reduce|findmax|broadcast|all_gather|reduce_scatter|allreduce", re.I)),
    ("optimizer", re.compile(r"fused_adamw|_fused_adamw|optimizer", re.I)),
    ("elementwise", re.compile(r"tensor_calc|dropout|embedding|add|mul|sub|div", re.I)),
]


def cat_of(name):
    for cat, rx in CATS:
        if rx.search(name):
            return cat
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("profiles", nargs="+", help="label=path")
    a = ap.parse_args()
    out = {}
    for item in a.profiles:
        label, path = item.split("=", 1)
        d = json.load(open(path))
        total = d.get("device_us_total", 0) or 0
        cats = {}
        for row in d.get("kernels_top", []):
            cat = cat_of(row["name"])
            c = cats.setdefault(cat, {"ms": 0.0, "calls": 0, "names": []})
            c["ms"] += row["device_us"] / 1000.0
            c["calls"] += row["calls"]
            if len(c["names"]) < 3:
                c["names"].append(row["name"])
        covered = sum(v["ms"] for v in cats.values())
        out[label] = {
            "wall_ms": d.get("wall_ms"),
            "device_ms_total": round(total / 1000.0, 1),
            "top_rows_device_ms": round(covered, 1),
            "top_rows_coverage_pct": round(100.0 * covered / (total / 1000.0), 1) if total else None,
            "categories": {k: {"ms": round(v["ms"], 1), "calls": v["calls"], "examples": v["names"]}
                           for k, v in sorted(cats.items(), key=lambda kv: -kv[1]["ms"])},
        }
    json.dump(out, open(a.out, "w"), indent=1)
    keys = ["gelu", "gemm", "cast_transpose", "attention", "layernorm", "reduce", "optimizer", "elementwise", "other"]
    print("label".ljust(14), " ".join(k[:12].rjust(13) for k in keys), "coverage")
    for label, d in out.items():
        vals = [d["categories"].get(k, {}).get("ms", 0) for k in keys]
        print(label.ljust(14), " ".join(f"{v:13.1f}" for v in vals), f"{d['top_rows_coverage_pct']}%")
    print("saved", a.out)


if __name__ == "__main__":
    main()

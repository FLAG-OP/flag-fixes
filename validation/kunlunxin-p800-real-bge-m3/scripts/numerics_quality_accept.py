#!/usr/bin/env python3
"""End-to-end retrieval non-inferiority check for issue #9.

Compares each candidate's fixed-validation metrics against the same-seed native checkpoint using
the declared margins, and validates the evidence itself: finite metrics, complete 9-group matrix,
same seed/order/checkpoint binding, 256 queries and 1024 candidates, and per-query global ranks.

    python3 numerics_quality_accept.py --quality-dir results-clean/numerics-2026-12-03-quality-300step \
        --criteria criteria_quality_v1.json --seeds s42,s43,s44 --configs gemm,gelu,all --out verdict.json
"""
from __future__ import annotations
import argparse, json, math, os, sys

METRICS = ("mrr", "recall@1", "recall@5", "recall@10", "ndcg@10")


def metrics_from_ranks(ranks):
    import math
    n = len(ranks)
    return {"queries": n,
            "mrr": sum(1.0 / r for r in ranks) / n,
            "recall@1": sum(r <= 1 for r in ranks) / n,
            "recall@5": sum(r <= 5 for r in ranks) / n,
            "recall@10": sum(r <= 10 for r in ranks) / n,
            "ndcg@10": sum((1.0 / math.log2(r + 1)) if r <= 10 else 0.0 for r in ranks) / n}


def load(path):
    if not os.path.exists(path):
        return None, f"missing {path}"
    try:
        return json.load(open(path)), None
    except Exception as e:  # noqa: BLE001
        return None, f"unreadable {path}: {type(e).__name__}: {e}"


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_doc(doc, expected_seed, label, native_doc=None, expected_config=None, expected_steps=None):
    """Return (errors, pending, recomputed_metrics).  Invalid evidence is an error."""
    errors, pending = [], []
    if doc.get("loaded") is None:
        errors.append(f"{label}: loaded=null (not a trained checkpoint)")
    else:
        loaded = doc["loaded"]
        if loaded.get("seed") != expected_seed:
            errors.append(f"{label}: checkpoint seed {loaded.get('seed')!r} != expected {expected_seed}")
        if not isinstance(loaded.get("checkpoint_sha16"), str):
            pending.append(f"{label}: no checkpoint digest")
        if loaded.get("missing") not in (0, None):
            errors.append(f"{label}: {loaded.get('missing')} parameters missing when loading")
        if expected_steps is not None and loaded.get("steps") != expected_steps:
            errors.append(f"{label}: checkpoint steps {loaded.get('steps')!r}, expected {expected_steps}")
    if expected_config is not None and doc.get("label") != label:
        errors.append(f"{label}: label={doc.get('label')!r}, expected {label}")
    if expected_config is not None:
        f = str((doc.get("loaded") or {}).get("file", ""))
        want = f"-{label.split('_')[0]}/trajectory/{expected_config}/final.pt"
        if want not in f:
            errors.append(f"{label}: checkpoint file {f!r} is not the {expected_config} record")
    if doc.get("queries") != 256:
        errors.append(f"{label}: queries={doc.get('queries')!r}, expected 256")
    if doc.get("global_candidates") != 1024:
        errors.append(f"{label}: global_candidates={doc.get('global_candidates')!r}, expected 1024")
    if doc.get("nonfinite", 0) != 0:
        errors.append(f"{label}: nonfinite={doc.get('nonfinite')!r}")
    ranks = doc.get("global_ranks")
    recomputed = None
    if not isinstance(ranks, list):
        pending.append(f"{label}: no global_ranks")
    elif len(ranks) != 256:
        errors.append(f"{label}: global_ranks length {len(ranks)} != 256")
    else:
        if any(not isinstance(r, int) or r < 1 or r > 1024 for r in ranks):
            errors.append(f"{label}: global_ranks contain invalid values")
        else:
            recomputed = metrics_from_ranks(ranks)
            archived = doc.get("global_metrics") or {}
            for key in METRICS:
                if not finite(archived.get(key)):
                    errors.append(f"{label}: archived metric {key} is not finite ({archived.get(key)!r})")
                elif abs(float(archived[key]) - float(recomputed[key])) > 1e-12:
                    errors.append(f"{label}: archived {key} {archived[key]} != recomputed {recomputed[key]}")
    gm = doc.get("global_metrics") or {}
    for key in METRICS:
        if not finite(gm.get(key)):
            errors.append(f"{label}: global metric {key} is not finite ({gm.get(key)!r})")
    if not isinstance(doc.get("query_order_sha16"), str):
        pending.append(f"{label}: no query_order_sha16")
    if not isinstance(doc.get("candidate_order_sha16"), str):
        pending.append(f"{label}: no candidate_order_sha16")
    if native_doc is not None:
        if doc.get("query_order_sha16") != native_doc.get("query_order_sha16"):
            errors.append(f"{label}: query order digest differs from native")
        if doc.get("candidate_order_sha16") != native_doc.get("candidate_order_sha16"):
            errors.append(f"{label}: candidate order digest differs from native")
    return errors, pending, recomputed


def judge(quality_dir, criteria, seeds, configs, tag="300"):
    crit = criteria if isinstance(criteria, dict) else json.load(open(criteria))
    rules = crit["rules"]
    expected_seeds = list(crit.get("expected_seeds", []))
    expected_configs = list(crit.get("expected_configs", []))
    seeds = [s.strip() for s in seeds if s.strip()]
    configs = [c.strip() for c in configs if c.strip()]
    checks, failures, pending = [], [], []
    if not seeds or not configs:
        return {"criteria": crit.get("version"), "checks": [], "failures": ["no seeds/configs selected"],
                "overall": "FAIL", "exit": 1}
    if set(seeds) != set(expected_seeds) or set(configs) != set(expected_configs):
        return {"criteria": crit.get("version"), "checks": [],
                "failures": [f"selected seeds/configs {seeds}/{configs} != expected {expected_seeds}/{expected_configs}"],
                "overall": "FAIL", "exit": 1}
    for seed in seeds:
        expected_seed = int(seed.lstrip("s"))
        npath = os.path.join(quality_dir, f"{seed}_{tag}_native.json")
        nd, err = load(npath)
        if nd is None:
            checks.append({"seed": seed, "config": "native", "verdict": "PENDING", "notes": [err]})
            pending.append(err); continue
        errors, pend, ng = validate_doc(nd, expected_seed, f"{seed}_{tag}_native",
                                        expected_config="native", expected_steps=int(tag))
        if errors or pend:
            checks.append({"seed": seed, "config": "native", "verdict": "FAIL" if errors else "PENDING", "notes": errors + pend})
            failures.extend(errors); pending.extend(pend); continue
        if ng is None:
            checks.append({"seed": seed, "config": "native", "verdict": "PENDING", "notes": ["no recomputed metrics"]})
            pending.append(f"{seed}/native: no recomputed metrics"); continue
        for cfg in configs:
            cpath = os.path.join(quality_dir, f"{seed}_{tag}_{cfg}.json")
            cd, err = load(cpath)
            if cd is None:
                checks.append({"seed": seed, "config": cfg, "verdict": "PENDING", "notes": [err]})
                pending.append(err); continue
            errors, pend, cg = validate_doc(cd, expected_seed, f"{seed}_{tag}_{cfg}",
                                            native_doc=nd, expected_config=cfg, expected_steps=int(tag))
            if errors or pend:
                checks.append({"seed": seed, "config": cfg, "verdict": "FAIL" if errors else "PENDING", "notes": errors + pend})
                failures.extend(errors); pending.extend(pend); continue
            if cg is None:
                checks.append({"seed": seed, "config": cfg, "verdict": "PENDING", "notes": ["no recomputed metrics"]})
                pending.append(f"{seed}/{cfg}: no recomputed metrics"); continue
            deltas = {}; bad = False; notes = []
            for key, rule in (("mrr", "mrr_delta_min"), ("ndcg@10", "ndcg10_delta_min"),
                              ("recall@10", "recall10_delta_min"), ("recall@1", "recall1_delta_min")):
                delta = float(cg[key]) - float(ng[key]); deltas[key] = delta
                if delta < float(rules[rule]["min"]):
                    bad = True; notes.append(f"{key} delta {delta:+.6f} below {rules[rule]['min']}")
            checks.append({"seed": seed, "config": cfg, "verdict": "FAIL" if bad else "PASS", "deltas": deltas, "notes": notes})
            if bad: failures.append(f"{seed}/{cfg}")
    if failures:
        overall = "FAIL"
    elif pending:
        overall = "PENDING"
    elif crit.get("signoff") != "owner-signed-off":
        overall = "PENDING"
    else:
        overall = "PASS"
    return {"criteria": crit.get("version"), "checks": checks, "failures": failures,
            "pending": pending, "overall": overall, "exit": {"PASS": 0, "FAIL": 1}.get(overall, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality-dir", required=True); ap.add_argument("--criteria", required=True)
    ap.add_argument("--seeds", default="s42,s43,s44"); ap.add_argument("--configs", default="gemm,gelu,all")
    ap.add_argument("--tag", default="300"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    crit = json.load(open(a.criteria))
    out = judge(a.quality_dir, crit, a.seeds.split(","), a.configs.split(","), a.tag)
    json.dump(out, open(a.out, "w"), indent=1)
    for c in out["checks"]:
        ds = c.get("deltas", {}); extra = ", ".join(f"{k} {v:+.6f}" for k, v in ds.items())
        print(f"{c['verdict']:<8} {c['seed']}/{c['config']:<6} {extra} {'; '.join(c['notes'])[:120]}")
    print(f"overall {out['overall']} (criteria {out['criteria']}); exit {out['exit']}")
    return out["exit"]


if __name__ == "__main__":
    raise SystemExit(main())

"""Aggregate results JSONs into README evidence tables (review round 1, item 1).

STRICT: every performance configuration must have exactly 3 independent
process files, each with all 18 ops and 30 valid samples per op — otherwise
this script exits non-zero and does NOT write the comparison tables (the old
version silently produced a formal table from 2 reps when one file was
missing). Multi-card evidence is aggregated from BOTH ranks.

Run from validation/ascend-910c-problem29/ after run_all.sh:
    python3 scripts/build_report.py
Writes results/report_summary.json + results/report_tables.md.
"""
import glob
import json
import math
import statistics
import sys
from pathlib import Path

R = Path("results")

PERF_LABELS = {
    "native": ("perf_native_r{}.json", "native", "baseline"),
    "gems_full_baseline": ("perf_gems_full_baseline_r{}.json", "gems_full", "baseline"),
    "gems_selective_baseline": ("perf_gems_selective_baseline_r{}.json", "gems_selective", "baseline"),
    "gems_full_candidate": ("perf_gems_full_candidate_r{}.json", "gems_full", "candidate"),
    "gems_selective_candidate": ("perf_gems_selective_candidate_r{}.json", "gems_selective", "candidate"),
}
OPS18 = {
    "cast_to/bfloat16", "cast_to/float32", "findmax/fp32", "gelu_and_mul/bf16",
    "gelu_and_mul_fused/bf16", "gelu_fwd_bwd_none/bfloat16", "gelu_fwd_bwd_none/float32",
    "gelu_fwd_none/bfloat16", "gelu_fwd_none/float32", "gelu_fwd_tanh/bfloat16",
    "gelu_fwd_tanh/float32", "mm_transposed/fp32", "mul_scalar/bfloat16", "mul_scalar/float32",
    "pointwise_add/bfloat16", "pointwise_add/float32", "sdpa_fwd/bf16", "transpose_copy/fp32",
}


def load(name):
    p = R / name
    return json.load(open(p)) if p.exists() else None


def require(cond, msg):
    if not cond:
        print(f"build_report: REFUSING to build tables — {msg}", file=sys.stderr)
        sys.exit(2)


def perf_table():
    table = {}
    for label, (pat, cfg, tree) in PERF_LABELS.items():
        files = [R / pat.format(i) for i in (1, 2, 3)]
        present = [f for f in files if f.exists()]
        require(len(present) == 3, f"perf config {label}: {len(present)}/3 independent process files present ({[f.name for f in files]})")
        per_op = {}
        for f in files:
            d = json.load(open(f))
            require(d.get("config") == cfg and d.get("tree_label") == tree,
                    f"{f.name}: config/tree {d.get('config')}/{d.get('tree_label')} != {cfg}/{tree}")
            require(d["results"]["_meta"]["all_ok"], f"{f.name}: op errors {d['results']['_meta']['op_errors']}")
            ops = {k: v for k, v in d["results"].items() if k != "_meta"}
            require(set(ops) == OPS18, f"{f.name}: op set mismatch")
            for op, v in ops.items():
                samples = v.get("samples_ms") or []
                require(len(samples) == 30, f"{f.name}: {op} has {len(samples)} samples, need 30")
                require(all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in samples),
                        f"{f.name}: {op} has non-finite or non-positive samples (review round 3)")
                for key in ("p50_ms", "p95_ms"):
                    val = v.get(key)
                    require(isinstance(val, (int, float)) and math.isfinite(val) and val > 0,
                            f"{f.name}: {op} {key} missing/non-finite/non-positive")
                per_op.setdefault(op, []).append(v)
        agg = {}
        for op, reps in per_op.items():
            p50 = statistics.median(v["p50_ms"] for v in reps)
            p95 = statistics.median(v["p95_ms"] for v in reps)
            agg[op] = {"p50_median_of_reps": round(p50, 4), "p95_median_of_reps": round(p95, 4),
                       "reps": len(reps), "samples_per_rep": 30,
                       "peak_mem_bytes_median": int(statistics.median(v["peak_mem_bytes"] for v in reps))}
        table[label] = {"reps": 3, "samples_per_rep": 30, "ops": agg}

    ratios = {}
    for label in ("gems_full_baseline", "gems_selective_baseline", "gems_full_candidate", "gems_selective_candidate"):
        ratios[label] = {op: round(table[label]["ops"][op]["p50_median_of_reps"] / table["native"]["ops"][op]["p50_median_of_reps"], 2)
                         for op in table["native"]["ops"]}
    slow = {label: sorted([op for op, r in rr.items() if r >= 3.0]) for label, rr in ratios.items()}
    near_parity = {label: sorted([op for op, r in rr.items() if r <= 1.1]) for label, rr in ratios.items()}
    cand_max_dev = max((abs(ratios["gems_full_candidate"][op] - ratios["gems_full_baseline"][op]) / ratios["gems_full_baseline"][op], op)
                       for op in ratios["gems_full_candidate"])
    return table, ratios, slow, near_parity, cand_max_dev


def accuracy_block():
    out = {}
    for label in ("baseline", "candidate"):
        d = load(f"accuracy_matrix_{label}.json")
        if not d:
            out[label] = "missing"
            continue
        s = d["summary"]
        fails = [r for r in d["rows"] if r["verdict"] == "FAIL"]
        by_op_class = {}
        for r in fails:
            key = f"{r['op']}|{r['dtype']}"
            by_op_class[key] = by_op_class.get(key, 0) + 1
        max_abs = max((r.get("normal_worst_abs_diff") or 0) for r in fails) if fails else 0.0
        fused_bwd_errors = sorted({r.get("fused_bwd_error") for r in d["rows"] if r.get("fused_bwd_error")})
        out[label] = {"summary": s, "fail_by_op_dtype": by_op_class,
                      "fail_max_abs_diff": max_abs, "fused_bwd_errors": fused_bwd_errors}
    return out


def probe_blocks():
    out = {}
    p3 = load("probe3_scaling_hits.json")
    if p3:
        out["probe3_scaling"] = {m: p3[m]["scaling"] for m in p3}
        out["probe3_hits"] = {m: p3[m]["gelu_bf16_kernels"][:3] for m in p3}
    p5 = load("probe5_overhead_attribution.json")
    if p5:
        out["probe5_fit"] = {op: {"native": p5["size_sweep"][op]["fit_native"], "gems": p5["size_sweep"][op]["fit_gems"]} for op in p5["size_sweep"]}
        out["probe5_enqueue"] = p5["child_measure"]
        out["probe5_direct_vs_aten"] = p5.get("direct_vs_aten")
        de = p5.get("device_exec") or {}
        dev_summary = {}
        for n in ("1228800", "12288000"):
            row = {}
            for opkey in ("gelu_fp32", "add_fp32"):
                nat = ((de.get("native") or {}).get(n) or {}).get(opkey) or {}
                gem = ((de.get("gems") or {}).get(n) or {}).get(opkey) or {}
                if nat.get("total_device_us_per_call") and gem.get("total_device_us_per_call"):
                    row[opkey] = {
                        "native_us_per_call": nat["total_device_us_per_call"],
                        "gems_us_per_call": gem["total_device_us_per_call"],
                        "ratio": round(gem["total_device_us_per_call"] / nat["total_device_us_per_call"], 2),
                        "native_kernels": nat.get("per_kernel"),
                        "gems_kernels": gem.get("per_kernel"),
                    }
            dev_summary[n] = row
        out["probe5_device_exec"] = dev_summary
    p7 = load("probe7_platform_blockers.json")
    if p7:
        out["probe7_blockers"] = {k: {"completed": v.get("completed"), "rc": v.get("rc")} for k, v in p7.items() if k != "conclusion"}
    return out


def adamw_block():
    out = {}
    c = load("adamw_check.json")
    if c:
        out["correctness"] = {
            dt: {"verdict": c[dt]["verdict"],
                 "stock_losses": c[dt].get("stock", {}).get("losses"),
                 "fused_losses": c[dt].get("fused", {}).get("losses"),
                 "stock_delta": c[dt].get("stock", {}).get("param_delta_maxabs"),
                 "fused_delta": c[dt].get("fused", {}).get("param_delta_maxabs")}
            for dt in ("float32", "bfloat16", "float16")
        }
        out["summary"] = c.get("summary")
    p6 = load("probe6_adamw_perf.json")
    if p6:
        out["perf"] = {
            kind: {k: {"step_ms_median": v.get("step_ms_median"), "enqueue_instances": v.get("enqueue_instances_per_step"),
                       "peak_mem_mb": round((v.get("peak_mem_bytes") or 0) / 1e6)} if isinstance(v, dict) else {"error": v}
                   for k, v in p6[kind].items()}
            for kind in ("single", "bge336") if kind in p6
        }
    return out


def small_model_block():
    rows = {}
    for f in sorted(glob.glob(str(R / "small_model" / "*.json"))):
        d = json.load(open(f))
        label = Path(f).stem
        rows[label] = {"config": d["config"], "tree": d["tree_label"],
                       "losses": d["losses"], "step_ms_last3": d["step_ms"][-3:],
                       "opt_ms_last3": d["optimizer_ms"][-3:],
                       "gelu_kernels": d["fwd_bwd_kernels_gelu"][:3],
                       "all_grads_finite": d["all_grads_finite"]}
    return rows


def multicard_block():
    out = {}
    for base in sorted(glob.glob(str(R / "probe8_*.rank*.json"))):
        d = json.load(open(base))
        name = Path(base).stem.rsplit(".rank", 1)[0]
        out.setdefault(name, {"mode": d["mode"], "config": d["config"], "world": d["world_size"], "ranks": {}})
        out[name]["ranks"][d["rank"]] = {
            "losses": d["losses_per_rank"], "step_ms_last3": d["step_ms_per_rank"][-3:],
            "allreduce_ok": d["allreduce_check"]["ok"], "grads_finite": d["grads_all_finite"],
            "param_sha_equal_across_ranks": None,
        }
    for name, rec in out.items():
        if rec["mode"] == "ddp" and len(rec["ranks"]) == 2:
            p0 = json.load(open(str(R / f"{name}.rank0.json"))).get("param_sha")
            p1 = json.load(open(str(R / f"{name}.rank1.json"))).get("param_sha")
            g0 = json.load(open(str(R / f"{name}.rank0.json"))).get("grad_sha")
            g1 = json.load(open(str(R / f"{name}.rank1.json"))).get("grad_sha")
            rec["param_sha_equal_across_ranks"] = p0 == p1
            rec["grad_sha_equal_across_ranks"] = g0 == g1
    return out


def env_block():
    d = load("env_record.json")
    if not d:
        return {}
    return {
        "device": "Ascend910_9382 (PCI 0xD803, 2 chips/board)",
        "cann": (d["cann"]["toolkit_info"]["stdout"] or "").replace("\n", " ")[:160],
        "versions": {k: d["versions"].get(k) for k in ("torch", "torch_npu", "flagtree_triton")},
        "baseline_tree": {"head": d["baseline_tree"]["head"], "dirty": d["baseline_tree"]["dirty"]},
        "candidate_tree": {"head": d["candidate_tree"]["head"], "dirty": d["candidate_tree"]["dirty"],
                           "diff_sha256": d["candidate_tree"].get("diff_sha256")},
        "candidate_diff_stat": (d.get("candidate_diff_stat") or "")[:600],
    }


def main():
    table, ratios, slow, near_parity, cand_max_dev = perf_table()
    out = {
        "env": env_block(),
        "accuracy": accuracy_block(),
        "perf": table,
        "perf_ratios_vs_native": ratios,
        "perf_slow_ops_ge_3x": slow,
        "perf_near_parity_ops_le_1_1x": near_parity,
        "candidate_vs_baseline_max_ratio_deviation": {"op": cand_max_dev[1], "deviation": round(cand_max_dev[0], 4)},
        **probe_blocks(),
        "adamw": adamw_block(),
        "small_model": small_model_block(),
        "multicard": multicard_block(),
    }
    with open(R / "report_summary.json", "w") as f:
        json.dump(out, f, indent=1)

    md = ["# generated tables (build_report.py)", "",
          "## 性能微基准（p50 ms，3 独立进程 × 30 样本/进程，中位）", ""]
    md.append("| 算子 | native | gems_full | full/native | selective | sel/native | cand_full | cand/native |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for op in table["native"]["ops"]:
        def g(label):
            return table[label]["ops"][op]["p50_median_of_reps"]
        md.append(f"| {op} | {g('native')} | {g('gems_full_baseline')} | {ratios['gems_full_baseline'][op]} | "
                  f"{g('gems_selective_baseline')} | {ratios['gems_selective_baseline'][op]} | "
                  f"{g('gems_full_candidate')} | {ratios['gems_full_candidate'][op]} |")
    md.append("")
    md.append(f"- ops with full/native >= 3.0: {len(slow['gems_full_baseline'])}/18")
    md.append(f"- ops at near parity (<=1.10x): {sorted(near_parity['gems_full_baseline'])}")
    md.append(f"- candidate vs baseline max ratio deviation: {cand_max_dev[1]} {cand_max_dev[0]*100:.1f}%")
    with open(R / "report_tables.md", "w") as f:
        f.write("\n".join(md))
    print(json.dumps({"slow_ge_3x": slow["gems_full_baseline"], "near_parity": near_parity["gems_full_baseline"],
                      "cand_max_dev": {"op": cand_max_dev[1], "pct": round(cand_max_dev[0]*100, 2)},
                      "accuracy": out["accuracy"], "probe7": out.get("probe7_blockers"),
                      "device_exec": out.get("probe5_device_exec")}, indent=1)[:3000])


if __name__ == "__main__":
    main()

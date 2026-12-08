"""Aggregate all results JSONs into the README evidence tables + machine-readable summary.

Run from validation/ascend-910c-problem29/ after run_all.sh completes:
    python3 scripts/build_report.py > results/report_summary.json
Writes results/report_tables.md (markdown fragments for README).
"""
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

R = Path("results")


def load(name):
    p = R / name
    return json.load(open(p)) if p.exists() else None


def p50_of_reps(perf_files):
    """per-op median across the 3 process reps of the per-process p50s."""
    out = {}
    srcs = []
    for f in perf_files:
        d = load(f)
        if d is None or not d["results"]["_meta"]["all_ok"]:
            continue
        srcs.append(d)
        for op, v in d["results"].items():
            if op == "_meta" or "error" in v:
                out.setdefault(op, []).append(None)
            else:
                out.setdefault(op, []).append(v["p50_ms"])
    agg = {}
    for op, vals in out.items():
        good = [v for v in vals if v is not None]
        agg[op] = {
            "p50_median_of_reps": round(statistics.median(good), 4) if good else None,
            "p95_median_of_reps": round(statistics.median([load(f)["results"][op]["p95_ms"] for f in perf_files if load(f) and load(f)["results"]["_meta"]["all_ok"] and "p95_ms" in load(f)["results"].get(op, {})]), 4) if good else None,
            "reps_ok": len(good),
            "reps_total": len(vals),
        }
    return agg, len(srcs)


def perf_table():
    cfgs = {
        "native": ["perf_native_r1.json", "perf_native_r2.json", "perf_native_r3.json"],
        "gems_full_baseline": [f"perf_gems_full_baseline_r{i}.json" for i in (1, 2, 3)],
        "gems_selective_baseline": [f"perf_gems_selective_baseline_r{i}.json" for i in (1, 2, 3)],
        "gems_full_candidate": [f"perf_gems_full_candidate_r{i}.json" for i in (1, 2, 3)],
        "gems_selective_candidate": [f"perf_gems_selective_candidate_r{i}.json" for i in (1, 2, 3)],
    }
    table = {}
    for label, files in cfgs.items():
        agg, n = p50_of_reps(files)
        table[label] = {"reps_completed": n, "ops": agg}
    # ratios vs native
    ratios = {}
    for label in ("gems_full_baseline", "gems_selective_baseline", "gems_full_candidate", "gems_selective_candidate"):
        rr = {}
        for op, v in table["native"]["ops"].items():
            g = table[label]["ops"].get(op, {})
            if v.get("p50_median_of_reps") and g.get("p50_median_of_reps"):
                rr[op] = round(g["p50_median_of_reps"] / v["p50_median_of_reps"], 2)
        ratios[label] = rr
    return table, ratios


def accuracy_block():
    out = {}
    for label in ("baseline", "candidate"):
        d = load(f"accuracy_matrix_{label}.json")
        if not d:
            out[label] = "missing"
            continue
        s = d["summary"]
        fails = [r for r in d["rows"] if r["verdict"] == "FAIL"]
        # injected case excluded from real-fail count
        real = [r for r in fails if not (label == "baseline" and r["case"] == "gelu_none|float32|contig|typical" and s.get("inject_fail"))]
        by_op = defaultdict(int)
        max_abs = 0.0
        for r in real:
            by_op[r["op"]] += 1
            w = r.get("normal_worst_abs_diff")
            if isinstance(w, (int, float)):
                max_abs = max(max_abs, w)
        out[label] = {
            "summary": s,
            "real_hard_fails": len(real),
            "real_fails_by_op": dict(by_op),
            "real_fail_max_abs_diff": max_abs,
        }
    inj = load("accuracy_matrix_inject.json")
    out["inject_selftest"] = inj["summary"] if inj else "missing"
    return out


def probe_blocks():
    out = {}
    p3 = load("probe3_scaling_hits.json")
    if p3:
        out["probe3_scaling"] = {m: p3[m]["scaling"] for m in p3}
        out["probe3_hits"] = {m: {"gelu_bf16": p3[m]["gelu_bf16_kernels"][:3]} for m in p3}
    p5 = load("probe5_overhead_attribution.json")
    if p5:
        out["probe5_fit"] = {op: {"native": p5["size_sweep"][op]["fit_native"], "gems": p5["size_sweep"][op]["fit_gems"]} for op in p5["size_sweep"]}
        out["probe5_enqueue"] = p5["child_measure"]
        out["probe5_direct_vs_aten"] = p5.get("direct_vs_aten")
    p7 = load("probe7_platform_blockers.json")
    if p7:
        out["probe7_blockers"] = {k: {"completed": v.get("completed"), "rc": v.get("rc")} for k, v in p7.items() if k != "conclusion"}
    return out


def adamw_block():
    out = {}
    c = load("adamw_check.json")
    if c:
        out["correctness"] = {dt: {"verdict": c[dt].get("verdict"), "stock_losses": c[dt].get("stock", {}).get("losses"), "fused_losses": c[dt].get("fused", {}).get("losses")} for dt in ("float32", "bfloat16", "float16")}
    p6 = load("probe6_adamw_perf.json")
    if p6:
        out["perf"] = {
            kind: {k: {"step_ms_median": v.get("step_ms_median"), "enqueue_instances": v.get("enqueue_instances_per_step"), "peak_mem_mb": round((v.get("peak_mem_bytes") or 0) / 1e6)} if isinstance(v, dict) else {"error": v} for k, v in p6[kind].items()}
            for kind in ("single", "bge336") if kind in p6
        }
    return out


def small_model_block():
    rows = {}
    for f in sorted(glob.glob(str(R / "small_model" / "*.json"))):
        d = json.load(open(f))
        label = Path(f).stem  # e.g. gems_full_baseline_r1
        rows[label] = {
            "config": d["config"], "tree": d["tree_label"],
            "losses": d["losses"], "step_ms_last3": d["step_ms"][-3:],
            "opt_ms_last3": d["optimizer_ms"][-3:],
            "gelu_kernels": d["fwd_bwd_kernels_gelu"][:3],
            "all_grads_finite": d["all_grads_finite"],
        }
    return rows


def multicard_block():
    out = {}
    for f in sorted(glob.glob(str(R / "probe8_*.json"))):
        d = json.load(open(f))
        out[Path(f).stem] = {
            "mode": d["mode"], "config": d["config"], "world": d["world_size"],
            "losses": d["losses_per_rank"], "step_ms_last3": d["step_ms_per_rank"][-3:],
            "allreduce_ok": d["allreduce_check"]["ok"], "grads_finite": d["grads_all_finite"],
        }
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
        "candidate_tree": {"head": d["candidate_tree"]["head"], "dirty": d["candidate_tree"]["dirty"], "diff_sha256": d["candidate_tree"].get("diff_sha256")},
        "candidate_diff_stat": d.get("candidate_diff_stat", "")[:600],
    }


def main():
    table, ratios = perf_table()
    out = {
        "env": env_block(),
        "accuracy": accuracy_block(),
        "perf": table,
        "perf_ratios_vs_native": ratios,
        **probe_blocks(),
        "adamw": adamw_block(),
        "small_model": small_model_block(),
        "multicard": multicard_block(),
    }
    with open(R / "report_summary.json", "w") as f:
        json.dump(out, f, indent=1)

    # markdown fragments
    md = ["# generated tables (build_report.py)", "", "## 性能微基准（p50 ms，3 独立进程中位，PR3 口径 12.25M 行）", ""]
    md.append("| 算子 | native | gems_full | full/native | selective | cand_full | cand/native |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for op in table["native"]["ops"]:
        if op == "_meta":
            continue

        def g(label):
            v = table[label]["ops"].get(op, {})
            return v.get("p50_median_of_reps")

        n = g("native")
        md.append(f"| {op} | {n} | {g('gems_full_baseline')} | {ratios['gems_full_baseline'].get(op, '-')} | {g('gems_selective_baseline')} | {g('gems_full_candidate')} | {ratios['gems_full_candidate'].get(op, '-')} |")
    md.append("")
    with open(R / "report_tables.md", "w") as f:
        f.write("\n".join(md))
    print(json.dumps({k: out[k] for k in ("accuracy", "probe7_blockers", "adamw") if k in out}, indent=1)[:2000])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Summarize the Issue #9 full-step performance suite.

Aggregation contract (matches the review on PR #24):

* single card: 3 independent runs x 6 measured steps x 40 samples/step.
  per-run median = median of the 6 step walls; headline = median of the 3
  per-run medians.  p50/p95 are over all 18 measured step walls.
  whole-window throughput = 720 samples / sum(18 step walls).
* 3-card FSDP2: 3 independent runs x 6 measured steps x 120 global samples.
  A distributed step's wall is the MAX of the three ranks' walls for that
  step.  per-run median = median of the 6 max-rank walls; headline = median
  of the 3 per-run medians.  p50/p95 are over all 18 max-rank walls.
  whole-window throughput = 2160 global samples / sum(18 max-rank walls);
  each distributed step is counted once, not once per rank.

The script refuses to silently summarize a missing/short run.  That is what
lets the runners' failure propagation reach the final table.
"""
import argparse
import glob
import json
import os
import statistics
import sys

SINGLE_CONFIGS = ("native", "gemm", "glue", "opt", "gelu_fixed", "all_fixed")
STOCK_CONFIGS = ("gelu", "all")
THREE_CONFIGS = ("native_reset", "all_reset")


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))]


def load(path):
    with open(path) as f:
        return json.load(f)


def need(ok, message):
    if not ok:
        raise SystemExit("summarize: " + message)


def validate_single(d, path, expected_steps):
    need(d.get("world", 1) == 1, f"{path}: expected world=1")
    need(int(d.get("steps", 0)) == expected_steps,
         f"{path}: steps={d.get('steps')} expected {expected_steps}")
    walls = d.get("steady_ms") or d.get("wall_ms_per_step") or []
    need(len(walls) == expected_steps,
         f"{path}: {len(walls)} step walls, expected {expected_steps}")
    need(int(d.get("samples_per_step", 0)) > 0, f"{path}: samples_per_step missing")
    need("median_ms" in d, f"{path}: median_ms missing")
    return walls


def summarize_single(root, cfgs, runs_expected, steps_expected, allow_incomplete, single_dir="single", optional=False):
    out = {}
    for cfg in cfgs:
        cfg_dir = os.path.join(root, single_dir, cfg)
        if optional and not os.path.isdir(cfg_dir):
            continue
        paths = [os.path.join(cfg_dir, f"run{i}.json") for i in range(1, runs_expected + 1)]
        if allow_incomplete:
            paths = [p for p in paths if os.path.exists(p)]
            if not paths:
                continue
        else:
            missing = [p for p in paths if not os.path.exists(p)]
            need(not missing, f"single/{cfg}: missing expected file(s): {missing}")
        per_run, all_steps, colds, fused, gems, actual, median_sps = [], [], [], None, None, None, []
        total_samples = 0
        for path in paths:
            d = load(path)
            walls = validate_single(d, path, steps_expected)
            per_run.append(float(d["median_ms"]))
            all_steps.extend(walls)
            colds.append(float(d.get("cold_ms", 0) or 0))
            median_sps.append(float(d.get("samples_per_s", int(d["samples_per_step"]) / (statistics.median(walls) / 1000.0))))
            total_samples += int(d["samples_per_step"]) * len(walls)
            fused = d.get("optimizer_impl", {}).get("fused") if fused is None else fused
            gems = d.get("gems_enabled") if gems is None else gems
            actual = d.get("flaggems_actual") if actual is None else actual
        total_ms = sum(all_steps)
        out[cfg] = {
            "runs": [round(x, 2) for x in per_run],
            "n_runs": len(per_run),
            "median_ms_median": statistics.median(per_run),
            "median_ms_min": min(per_run),
            "median_ms_max": max(per_run),
            "p50_ms": pct(all_steps, .50),
            "p95_ms": pct(all_steps, .95),
            "whole_window_samples": total_samples,
            "whole_window_ms": round(total_ms, 1),
            "samples_per_s": round(total_samples / (total_ms / 1000.0), 3),
            "samples_per_s_median_step": round(statistics.median(median_sps), 3),
            "cold_ms_median": statistics.median(colds),
            "optimizer_fused": bool(fused),
            "gems_enabled": bool(gems),
            "flaggems_actual": actual,
            "source_files": paths,
        }
    return out


def summarize_three(root, cfgs, runs_expected, steps_expected, allow_incomplete, three_dir="fsdp2-reset3"):
    out = {}
    for cfg in cfgs:
        run_dirs = [os.path.join(root, three_dir, cfg, f"r{i}") for i in range(1, runs_expected + 1)]
        if allow_incomplete:
            run_dirs = [d for d in run_dirs if os.path.isdir(d)]
            if not run_dirs:
                continue
        else:
            missing = [d for d in run_dirs if not os.path.isdir(d)]
            need(not missing, f"fsdp2-reset3/{cfg}: missing expected run dir(s): {missing}")
        per_run, all_steps, colds, fused, rank_medians_all = [], [], [], None, []
        total_samples, total_ms = 0, 0.0
        expected_rank_files = [f"rank{i}.json" for i in range(3)]
        for rd in run_dirs:
            ranks = []
            for name in expected_rank_files:
                path = os.path.join(rd, name)
                need(os.path.exists(path), f"{rd}: missing {name}")
                d = load(path)
                need(int(d.get("world", 0)) == 3, f"{path}: world={d.get('world')} expected 3")
                need(int(d.get("steps", 0)) == steps_expected,
                     f"{path}: steps={d.get('steps')} expected {steps_expected}")
                walls = d.get("wall_ms_per_step") or []
                need(len(walls) == steps_expected,
                     f"{path}: {len(walls)} step walls, expected {steps_expected}")
                need(int(d.get("samples_per_step", 0)) > 0, f"{path}: samples_per_step missing")
                ranks.append((path, d, walls))
            counts = {len(w) for _, _, w in ranks}
            need(len(counts) == 1, f"{rd}: rank step counts differ: {[len(w) for _, _, w in ranks]}")
            step_walls = [max(w[i] for _, _, w in ranks) for i in range(steps_expected)]
            per_run.append(statistics.median(step_walls))
            all_steps.extend(step_walls)
            total_ms += sum(step_walls)
            total_samples += int(ranks[0][1]["samples_per_step"]) * steps_expected
            colds.append(float(ranks[0][1].get("cold_ms", 0) or 0))
            if fused is None:
                fused = ranks[0][1].get("optimizer_impl", {}).get("fused")
            rank_medians_all.append([round(statistics.median(w), 2) for _, _, w in ranks])
        out[cfg] = {
            "runs": [round(x, 2) for x in per_run],
            "n_runs": len(per_run),
            "median_ms_median": statistics.median(per_run),
            "median_ms_min": min(per_run),
            "median_ms_max": max(per_run),
            "p50_ms": pct(all_steps, .50),
            "p95_ms": pct(all_steps, .95),
            "whole_window_samples": total_samples,
            "whole_window_ms": round(total_ms, 1),
            "samples_per_s": round(total_samples / (total_ms / 1000.0), 3),
            "rank_medians": rank_medians_all,
            "cold_ms_median": statistics.median(colds),
            "optimizer_fused": bool(fused),
            "step_wall": "max over the three ranks for each step",
            "source_files": run_dirs,
        }
    return out


def add_deltas(table, base):
    if base not in table:
        return
    b = table[base]
    for cfg, v in table.items():
        v["time_vs_native_pct"] = (v["median_ms_median"] / b["median_ms_median"] - 1) * 100
        v["throughput_vs_native_pct"] = (v["samples_per_s"] / b["samples_per_s"] - 1) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--single-dir", default="single")
    ap.add_argument("--three-dir", default="fsdp2-reset3")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="only for diagnostics; the default refuses to summarize a missing run")
    a = ap.parse_args()

    single = summarize_single(a.root, SINGLE_CONFIGS, a.runs, a.steps, a.allow_incomplete, a.single_dir)
    stock = summarize_single(a.root, STOCK_CONFIGS, a.runs, a.steps, a.allow_incomplete, a.single_dir, optional=True)
    three = summarize_three(a.root, THREE_CONFIGS, a.runs, a.steps, a.allow_incomplete, a.three_dir)
    if not a.allow_incomplete:
        missing_single = [c for c in SINGLE_CONFIGS if c not in single]
        need(not missing_single, f"single_card: missing configs {missing_single} under {a.single_dir}")
        missing_three = [c for c in THREE_CONFIGS if c not in three]
        need(not missing_three, f"three_card_fsdp2: missing configs {missing_three} under {a.three_dir}")
    add_deltas(single, "native")
    add_deltas(three, "native_reset")
    out = {
        "root": a.root,
        "aggregation": {
            "single_card": {
                "runs": a.runs, "steps_per_run": a.steps, "samples_per_step": 40,
                "total_samples": 40 * a.steps * a.runs,
                "headline": "median of the per-run medians of the 6 measured step walls",
                "p50_p95": "over all measured step walls across the runs",
                "throughput": "total samples / total measured wall (whole window)",
                "source_dir": a.single_dir,
            },
            "three_card_fsdp2": {
                "runs": a.runs, "steps_per_run": a.steps, "ranks": 3,
                "global_samples_per_step": 120,
                "total_samples": 120 * a.steps * a.runs,
                "step_wall": "max of the three ranks' walls for that step",
                "headline": "median of the per-run medians of the max-rank step walls",
                "p50_p95": "over all max-rank step walls across the runs",
                "throughput": "total global samples / total measured wall (each distributed step counted once)",
                "source_dir": a.three_dir,
            },
        },
        "single_card": single,
        "single_card_stock_evidence": stock,
        "three_card_fsdp2": three,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)

    print("single card (whole-window throughput):")
    for cfg, v in single.items():
        print(f"  {cfg:<11} median {v['median_ms_median']:.1f} ms "
              f"(runs {v['median_ms_min']:.1f}-{v['median_ms_max']:.1f}) "
              f"p95 {v['p95_ms']:.1f} samples/s {v['samples_per_s']:.2f} "
              f"time {v.get('time_vs_native_pct', 0):+.1f}% "
              f"throughput {v.get('throughput_vs_native_pct', 0):+.1f}%")
    if stock:
        print("single card stock FlagGems (invalid for the final config; evidence only):")
        for cfg, v in stock.items():
            print(f"  {cfg:<11} median {v['median_ms_median']:.1f} ms samples/s {v['samples_per_s']:.2f}")
    print("3-card FSDP2, max-rank step wall (whole-window throughput):")
    for cfg, v in three.items():
        print(f"  {cfg:<13} median {v['median_ms_median']:.1f} ms "
              f"(runs {v['median_ms_min']:.1f}-{v['median_ms_max']:.1f}) "
              f"p95 {v['p95_ms']:.1f} samples/s {v['samples_per_s']:.2f} "
              f"time {v.get('time_vs_native_pct', 0):+.1f}% "
              f"throughput {v.get('throughput_vs_native_pct', 0):+.1f}%")
    print("saved", a.out)


if __name__ == "__main__":
    main()

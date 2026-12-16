#!/usr/bin/env python3
"""Analyze the fixed long-window single-card A/B (5 warmup + 50 timed steps)."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics

PAIRS = [
    ("pair1", "on->off", "v3_on_p1", "v3_off_p1"),
    ("pair2", "off->on", "v3_on_p2", "v3_off_p2"),
    ("pair3", "on->off", "v3_on_p3", "v3_off_p3"),
]
RUNS = ["v3_on_p1", "v3_off_p1", "v3_off_p2", "v3_on_p2", "v3_on_p3", "v3_off_p3"]


def parse_log(path):
    rows = []
    for ln in open(path, errors="replace"):
        m = re.search(
            r"^(\d+\.\d+) .*epoch=1 optimizer_step=(\d+) running_loss=([\d.]+) window_loss=([\d.]+) lr=([^ ]+)",
            ln,
        )
        if m:
            rows.append({
                "t": float(m.group(1)), "step": int(m.group(2)),
                "running_loss": float(m.group(3)), "window_loss": float(m.group(4)),
                "lr": m.group(5),
            })
    return rows


def pct(new, old):
    return round((new - old) / old * 100.0, 2) if old else None


def nearest_rank_p95(vals):
    s = sorted(vals)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def run_stats(name, root, logdir):
    cfg_dir = os.path.join(root, name, "r1")
    log_path = os.path.join(logdir, f"{name}_r1.log")
    rows = parse_log(log_path)
    steps = [r["step"] for r in rows]
    if steps != list(range(1, 56)):
        raise SystemExit(f"{name}: expected optimizer steps 1..55, got {len(steps)} ({steps[:3]}...{steps[-3:]})")
    walls = [(rows[i]["t"] - rows[i - 1]["t"]) * 1000.0 for i in range(5, 55)]
    s_ms = sum(walls)
    env = json.load(open(os.path.join(cfg_dir, "run_env.json")))
    fp = json.load(open(os.path.join(cfg_dir, "input-fingerprint.json")))
    metrics = json.load(open(os.path.join(cfg_dir, "metrics.json")))
    complete = json.load(open(os.path.join(cfg_dir, "training_complete.json")))
    res = json.load(open(os.path.join(cfg_dir, "resource_peak.json")))
    timing = json.load(open(os.path.join(cfg_dir, "run_timing.json")))
    fp_timing_path = os.path.join(cfg_dir, "fingerprint_timing.json")
    fp_timing = json.load(open(fp_timing_path)) if os.path.exists(fp_timing_path) else {}
    ctx_before_path = os.path.join(cfg_dir, "context_before.json")
    ctx_after_path = os.path.join(cfg_dir, "context_after.json")
    ctx_before = json.load(open(ctx_before_path)) if os.path.exists(ctx_before_path) else {}
    ctx_after = json.load(open(ctx_after_path)) if os.path.exists(ctx_after_path) else {}
    mode = "on" if "_on_" in name else "off"
    expected = {
        "FLAGSCALE_PINNED_H2D": mode == "on",
        "FLAGSCALE_FAST_ATTN_MASK": mode == "on",
        "FLAGSCALE_DEFER_LOSS_SYNC": mode == "on",
        "FLAGSCALE_STRICT_STATS": False,
    }
    switches_ok = all(env.get("switch_snapshot", {}).get(k, {}).get("parsed") is v for k, v in expected.items())
    loaded = env.get("loaded_module_files") or {}
    source = env.get("source_sha256") or {}
    rel_by_mod = {
        "flagscale.train.train_retrieval": "flagscale/train/train_retrieval.py",
        "flagscale.models.retrieval.transformer_encoder": "flagscale/models/retrieval/transformer_encoder.py",
        "flagscale.train.losses.retrieval": "flagscale/train/losses/retrieval.py",
    }
    loaded_hashes = {}
    loaded_matches = True
    for mod, rel in rel_by_mod.items():
        item = loaded.get(mod)
        loaded_hashes[mod] = None if not isinstance(item, dict) else item.get("sha256")
        if not isinstance(item, dict) or item.get("sha256") != source.get(rel):
            loaded_matches = False
    return {
        "name": name, "mode": mode, "card": env.get("card"),
        "log": log_path, "config_dir": cfg_dir,
        "optimizer_steps": len(rows), "timed_steps": len(walls), "warmup_steps": 5,
        "intervals_ms": [round(x, 1) for x in walls],
        "median_ms": round(statistics.median(walls), 2),
        "p50_ms": round(statistics.median(walls), 2),
        "p95_ms": round(nearest_rank_p95(walls), 1),
        "max_ms": round(max(walls), 1), "min_ms": round(min(walls), 1),
        "sum_ms": round(s_ms, 1), "throughput_sps": round(2000.0 / (s_ms / 1000.0), 3),
        "switches_ok": switches_ok,
        "switch_snapshot": env.get("switch_snapshot"),
        "source_sha256": source, "loaded_hashes": loaded_hashes,
        "loaded_matches_tree": loaded_matches,
        "env": env.get("env"),
        "metrics": {k: metrics.get(k) for k in ("task", "epochs", "train_loss", "validation_loss", "test_loss", "world_size", "config")},
        "training_complete": complete,
        "config_sha256": env.get("config_sha256"),
        "input_fingerprint": {
            "all_steps_sha16": fp.get("all_steps_sha16"),
            "steps_recorded": len(fp.get("step_hashes", {})),
            "micro_batches_recorded": fp.get("micro_batches_recorded"),
            "batches_requested": fp.get("batches_requested"),
            "step_hashes": fp.get("step_hashes"),
        },
        "losses_6dp": [round(r["window_loss"], 6) for r in rows],
        "lrs": [r["lr"] for r in rows],
        "resource": res,
        "run_timing": timing,
        "fingerprint_timing": fp_timing,
        "context": {
            "before_path": ctx_before_path, "after_path": ctx_after_path,
            "before_timestamp_utc": ctx_before.get("timestamp_utc"),
            "after_timestamp_utc": ctx_after.get("timestamp_utc"),
            "before_card_lines": ctx_before.get("xpu_smi_card", []),
            "after_card_lines": ctx_after.get("xpu_smi_card", []),
            "before_related_processes": ctx_before.get("related_processes", []),
            "after_related_processes": ctx_after.get("related_processes", []),
            "before_loadavg": ctx_before.get("loadavg"),
            "after_loadavg": ctx_after.get("loadavg"),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_recs = {}
    for name in RUNS:
        try:
            run_recs[name] = run_stats(name, args.root, args.logdir)
        except SystemExit as exc:
            print("INCOMPLETE", exc)
            raise
    full_wall = {}
    for line in open(os.path.join(args.root, "full_wall.jsonl")):
        d = json.loads(line)
        full_wall[d["name"]] = d
    for name, rec in run_recs.items():
        rec["full_wall"] = full_wall.get(name)
        rec["full_wall_s"] = full_wall.get(name, {}).get("wall_s")
    # Cross-run validation.
    fp_hashes = {name: r["input_fingerprint"]["all_steps_sha16"] for name, r in run_recs.items()}
    fp_dict_equal = all(r["input_fingerprint"]["step_hashes"] == run_recs[RUNS[0]]["input_fingerprint"]["step_hashes"] for r in run_recs.values())
    losses_equal = all(r["losses_6dp"] == run_recs[RUNS[0]]["losses_6dp"] for r in run_recs.values())
    lrs_equal = all(r["lrs"] == run_recs[RUNS[0]]["lrs"] for r in run_recs.values())
    metrics_equal = all(
        all(r["metrics"].get(k) == run_recs[RUNS[0]]["metrics"].get(k)
            for k in ("train_loss", "validation_loss", "test_loss", "config"))
        for r in run_recs.values()
    )
    source_hashes_equal = all(r["source_sha256"] == run_recs[RUNS[0]]["source_sha256"] for r in run_recs.values())
    config_hashes_by_run = {name: r["config_sha256"] for name, r in run_recs.items()}
    config_fields_equal = all(r["metrics"].get("config") == run_recs[RUNS[0]]["metrics"].get("config") for r in run_recs.values())
    all_switches_ok = all(r["switches_ok"] for r in run_recs.values())
    all_loaded_match = all(r["loaded_matches_tree"] for r in run_recs.values())
    all_rc_zero = all(r["full_wall"] and r["full_wall"].get("rc") == 0 for r in run_recs.values())
    all_55 = all(r["optimizer_steps"] == 55 and r["timed_steps"] == 50 for r in run_recs.values())
    all_220_fp = all(r["input_fingerprint"]["micro_batches_recorded"] == 220 and r["input_fingerprint"]["steps_recorded"] == 55 for r in run_recs.values())
    validations = {
        "all_runs_rc0": all_rc_zero,
        "all_runs_55_optimizer_steps": all_55,
        "all_runs_220_micro_batches_55_step_fingerprints": all_220_fp,
        "input_fingerprint_step_hashes_equal_all_runs": fp_dict_equal and len(set(fp_hashes.values())) == 1,
        "input_fingerprint_all_steps_sha16": fp_hashes,
        "loss_lr_equal_all_runs": losses_equal and lrs_equal,
        "metrics_train_val_test_equal_all_runs": metrics_equal,
        "metrics_config_fields_equal_all_runs": config_fields_equal,
        "config_sha256_by_run_note": "config_sha256 differs only because output_dir/config path is per-run; metrics config fields are equal",
        "config_sha256_by_run": config_hashes_by_run,
        "source_hashes_equal_all_runs": source_hashes_equal,
        "loaded_module_hashes_match_tree_all_runs": all_loaded_match,
        "switch_snapshots_correct_all_runs": all_switches_ok,
    }
    # Pair summaries.
    pairs = {}
    all_diffs = []
    all_on_steps = []
    all_off_steps = []
    for pair, order, on_name, off_name in PAIRS:
        on, off = run_recs[on_name], run_recs[off_name]
        diffs = [round(a - b, 1) for a, b in zip(on["intervals_ms"], off["intervals_ms"])]
        all_diffs.extend(diffs)
        all_on_steps.extend(on["intervals_ms"])
        all_off_steps.extend(off["intervals_ms"])
        slow = []
        for i, (a, b) in enumerate(zip(on["intervals_ms"], off["intervals_ms"])):
            if a >= b:
                slow.append({"optimizer_step": 6 + i, "timed_step_index": i + 1,
                             "on_ms": a, "off_ms": b, "on_minus_off_ms": round(a - b, 1)})
        pairs[pair] = {
            "order": order, "on_run": on_name, "off_run": off_name,
            "on": {k: on[k] for k in ("median_ms", "p50_ms", "p95_ms", "max_ms", "min_ms", "sum_ms", "throughput_sps", "full_wall_s", "resource")},
            "off": {k: off[k] for k in ("median_ms", "p50_ms", "p95_ms", "max_ms", "min_ms", "sum_ms", "throughput_sps", "full_wall_s", "resource")},
            "paired_step_diffs_ms": diffs,
            "paired_diff_median_ms": round(statistics.median(diffs), 2),
            "on_minus_off_median_ms": round(on["median_ms"] - off["median_ms"], 2),
            "on_minus_off_median_pct": pct(on["median_ms"], off["median_ms"]),
            "on_minus_off_sum_ms": round(on["sum_ms"] - off["sum_ms"], 1),
            "on_minus_off_sum_pct": pct(on["sum_ms"], off["sum_ms"]),
            "throughput_pct": pct(on["throughput_sps"], off["throughput_sps"]),
            "on_faster_steps": sum(1 for a, b in zip(on["intervals_ms"], off["intervals_ms"]) if a < b),
            "on_slower_or_equal_steps": slow,
            "full_wall_delta_pct": pct(on["full_wall_s"], off["full_wall_s"]),
        }
    off_sums_3 = [run_recs[n]["sum_ms"] for n in ("v3_off_p1", "v3_off_p2", "v3_off_p3")]
    on_sums_3 = [run_recs[n]["sum_ms"] for n in ("v3_on_p1", "v3_on_p2", "v3_on_p3")]
    off_sum_3 = sum(off_sums_3)
    on_sum_3 = sum(on_sums_3)
    off_wall_3 = [run_recs[n]["full_wall_s"] for n in ("v3_off_p1", "v3_off_p2", "v3_off_p3")]
    on_wall_3 = [run_recs[n]["full_wall_s"] for n in ("v3_on_p1", "v3_on_p2", "v3_on_p3")]
    off_rss = [run_recs[n]["resource"].get("host_rss_peak_kb") for n in ("v3_off_p1", "v3_off_p2", "v3_off_p3")]
    on_rss = [run_recs[n]["resource"].get("host_rss_peak_kb") for n in ("v3_on_p1", "v3_on_p2", "v3_on_p3")]
    off_mem = [run_recs[n]["resource"].get("device_used_peak_mib") for n in ("v3_off_p1", "v3_off_p2", "v3_off_p3")]
    on_mem = [run_recs[n]["resource"].get("device_used_peak_mib") for n in ("v3_on_p1", "v3_on_p2", "v3_on_p3")]
    off_medians = [run_recs[n]["median_ms"] for n in ("v3_off_p1", "v3_off_p2", "v3_off_p3")]
    on_medians = [run_recs[n]["median_ms"] for n in ("v3_on_p1", "v3_on_p2", "v3_on_p3")]
    summary = {
        "label": "strict_safe_host long-window A/B v3",
        "design": {
            "warmup_steps": 5, "timed_steps_per_run": 50, "timed_optimizer_steps": "6..55",
            "samples_per_run_timed": 2000, "pairs": 3, "runs": 6, "card": 3,
            "timed_values": "50 complete optimizer updates per run, 150 paired steps (6000 timed samples per arm)",
            "retention_rule": "all valid runs/steps retained; no outlier exclusion",
        },
        "validations": validations,
        "runs": run_recs,
        "pairs": pairs,
        "aggregate": {
            "all_pairs_retained": True,
            "off_window_sum_ms": round(off_sum_3, 1),
            "on_window_sum_ms": round(on_sum_3, 1),
            "off_sum_from_raw_timestamps_s": off_sum_3 / 1000.0,
            "on_sum_from_raw_timestamps_s": on_sum_3 / 1000.0,
            "on_minus_off_sum_ms": round(on_sum_3 - off_sum_3, 1),
            "on_minus_off_sum_pct": pct(on_sum_3, off_sum_3),
            "off_throughput_sps": round(6000.0 / (off_sum_3 / 1000.0), 3),
            "on_throughput_sps": round(6000.0 / (on_sum_3 / 1000.0), 3),
            "throughput_pct": pct(6000.0 / (on_sum_3 / 1000.0), 6000.0 / (off_sum_3 / 1000.0)),
            "on_faster_steps": sum(1 for a, b in zip(all_on_steps, all_off_steps) if a < b),
            "total_paired_steps": len(all_diffs),
            "paired_diff_median_ms": round(statistics.median(all_diffs), 2),
            "on_p50_all_steps_ms": round(statistics.median(all_on_steps), 2),
            "off_p50_all_steps_ms": round(statistics.median(all_off_steps), 2),
            "on_p95_all_steps_ms": round(nearest_rank_p95(all_on_steps), 1),
            "off_p95_all_steps_ms": round(nearest_rank_p95(all_off_steps), 1),
            "on_max_step_ms": max(all_on_steps),
            "off_max_step_ms": max(all_off_steps),
            "on_median_of_run_medians_ms": round(statistics.median(on_medians), 2),
            "off_median_of_run_medians_ms": round(statistics.median(off_medians), 2),
            "median_of_run_medians_pct": pct(statistics.median(on_medians), statistics.median(off_medians)),
            "off_full_wall_s": [round(x, 3) for x in off_wall_3],
            "on_full_wall_s": [round(x, 3) for x in on_wall_3],
            "off_full_wall_median_s": round(statistics.median(off_wall_3), 3),
            "on_full_wall_median_s": round(statistics.median(on_wall_3), 3),
            "full_wall_median_pct": pct(statistics.median(on_wall_3), statistics.median(off_wall_3)),
            "off_window_sums_ms": off_sums_3,
            "on_window_sums_ms": on_sums_3,
            "off_window_sum_range_ms": round(max(off_sums_3) - min(off_sums_3), 1),
            "on_window_sum_range_ms": round(max(on_sums_3) - min(on_sums_3), 1),
            "off_window_sum_range_pct_of_median": round((max(off_sums_3) - min(off_sums_3)) / statistics.median(off_sums_3) * 100, 2),
            "on_window_sum_range_pct_of_median": round((max(on_sums_3) - min(on_sums_3)) / statistics.median(on_sums_3) * 100, 2),
            "off_host_rss_peak_kb": off_rss,
            "on_host_rss_peak_kb": on_rss,
            "off_host_rss_peak_max_kb": max(off_rss),
            "on_host_rss_peak_max_kb": max(on_rss),
            "off_device_peak_mib": off_mem,
            "on_device_peak_mib": on_mem,
            "off_device_peak_max_mib": max(off_mem),
            "on_device_peak_max_mib": max(on_mem),
            "pairs_improved": {p: pairs[p]["on_minus_off_sum_ms"] < 0 for p in pairs},
            "all_pairs_individual_sum_improved": all(pairs[p]["on_minus_off_sum_ms"] < 0 for p in pairs),
            "on_slower_or_equal_steps": [
                {"pair": p, **x} for p in pairs for x in pairs[p]["on_slower_or_equal_steps"]
            ],
        },
    }
    json.dump(summary, open(args.out, "w"), indent=1)
    print(json.dumps(summary["validations"], indent=1))
    print(json.dumps(summary["aggregate"], indent=1)[:4000])
    print("saved", args.out)


if __name__ == "__main__":
    main()

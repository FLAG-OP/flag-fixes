#!/usr/bin/env python3
"""Summarize the original-entry (train_retrieval.py) runs.

The runner timestamps every stdout line.  A line `epoch=1 optimizer_step=N ...`
is printed after optimizer step N, so t(N+1)-t(N) is the wall of step N+1
(data/tokenize + forward/backward + optimizer + syncs inside the trainer).
The first step's wall is `parallelism` -> step 1.
"""
import argparse
import json
import os
import re
import statistics

STEP_RE = re.compile(r"^([0-9]+\.[0-9]+)\s+.*optimizer_step=(\d+)")
PAR_RE = re.compile(r"^([0-9]+\.[0-9]+)\s+parallelism=")
TEST_RE = re.compile(r"^([0-9]+\.[0-9]+)\s+test_loss=")
SAVE_RE = re.compile(r"^([0-9]+\.[0-9]+)\s+saved checkpoint to")
LOSS_RE = re.compile(r"optimizer_step=(\d+).*window_loss=([0-9.]+).*lr=([0-9.eE+-]+)")


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))]


def parse_log(path):
    steps = {}
    par = None
    test = None
    save = None
    losses = {}
    first = None
    with open(path, errors="ignore") as f:
        for line in f:
            if first is None:
                m = re.match(r"^([0-9]+\.[0-9]+)", line)
                if m:
                    first = float(m.group(1))
            m = STEP_RE.match(line)
            if m:
                steps[int(m.group(2))] = float(m.group(1))
                lm = LOSS_RE.search(line)
                if lm:
                    losses[int(lm.group(1))] = {"window_loss": float(lm.group(2)), "lr": float(lm.group(3))}
                continue
            m = PAR_RE.match(line)
            if m:
                par = float(m.group(1))
                continue
            m = TEST_RE.match(line)
            if m:
                test = float(m.group(1))
                continue
            m = SAVE_RE.match(line)
            if m and save is None:
                save = float(m.group(1))
    if par is None or not steps:
        raise SystemExit(f"parse: {path}: no parallelism/optimizer_step lines")
    n = max(steps)
    if sorted(steps) != list(range(1, n + 1)):
        raise SystemExit(f"parse: {path}: non-contiguous steps {sorted(steps)}")
    intervals = [steps[i + 1] - steps[i] for i in range(1, n)]
    return {
        "path": path,
        "first": first,
        "parallelism": par,
        "steps": steps,
        "intervals_ms": [round(x * 1000, 1) for x in intervals],
        "startup_ms": round((par - first) * 1000, 1) if first else None,
        "cold_step_ms": round((steps[1] - par) * 1000, 1),
        "eval_to_test_ms": round((test - steps[n]) * 1000, 1) if test else None,
        "final_save_ms": round((save - test) * 1000, 1) if save and test else None,
        "losses": losses,
        "n_steps": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="native,stock_selective,gelu_fixed,all_fixed,gemm,glue")
    ap.add_argument("--reps", default="1,2,3")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--samples-per-step", type=int, default=40)
    a = ap.parse_args()
    reps = [int(x) for x in a.reps.split(",")]
    table = {}
    for cfg in a.configs.split(","):
        runs = []
        for rep in reps:
            log = os.path.join(a.logs, f"{cfg}_r{rep}.log")
            if not os.path.exists(log):
                continue
            runs.append(parse_log(log))
        if not runs:
            continue
        measured = []
        for r in runs:
            r["measured_ms"] = r["intervals_ms"][a.warmup:]
            r["measured_median_ms"] = round(statistics.median(r["measured_ms"]), 1) if r["measured_ms"] else None
            r["measured_samples"] = len(r["measured_ms"]) * a.samples_per_step
            r["measured_sps"] = round(r["measured_samples"] / (sum(r["measured_ms"]) / 1000.0), 3) if r["measured_ms"] else None
            measured.extend(r["measured_ms"])
        total_samples = sum(r["measured_samples"] for r in runs)
        total_ms = sum(sum(r["measured_ms"]) for r in runs)
        table[cfg] = {
            "runs": runs,
            "n_runs": len(runs),
            "median_ms_median": statistics.median([r["measured_median_ms"] for r in runs]),
            "median_ms_min": min(r["measured_median_ms"] for r in runs),
            "median_ms_max": max(r["measured_median_ms"] for r in runs),
            "p50_ms": pct(measured, .50),
            "p95_ms": pct(measured, .95),
            "whole_window_samples": total_samples,
            "whole_window_ms": round(total_ms, 1),
            "samples_per_s": round(total_samples / (total_ms / 1000.0), 3),
            "cold_step_ms_median": statistics.median([r["cold_step_ms"] for r in runs]),
            "startup_ms_median": statistics.median([r["startup_ms"] for r in runs]),
            "eval_to_test_ms_median": statistics.median([r["eval_to_test_ms"] for r in runs if r["eval_to_test_ms"]]),
            "final_save_ms_median": statistics.median([r["final_save_ms"] for r in runs if r["final_save_ms"]]),
            "source_logs": [r["path"] for r in runs],
        }
    if "native" in table:
        b = table["native"]
        for cfg, v in table.items():
            v["time_vs_native_pct"] = (v["median_ms_median"] / b["median_ms_median"] - 1) * 100
            v["throughput_vs_native_pct"] = (v["samples_per_s"] / b["samples_per_s"] - 1) * 100
    out = {
        "aggregation": {
            "entry": "flagscale.train.train_retrieval",
            "measured_steps": f"steps {a.warmup + 1}..15 (warmup {a.warmup})",
            "step_wall": "optimizer_step=N log timestamp to N+1; includes data/tokenize + fwd/bwd + optimizer + trainer syncs",
            "cold_step": "parallelism line to optimizer_step=1",
            "throughput": "measured samples / sum of measured step walls (whole window)",
            "excluded": "eval/test and final checkpoint save are reported separately, not in the measured step window",
        },
        "configs": table,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("config        runs  median_ms  p50/p95      samples/s  time_vs_native  throughput")
    for cfg, v in table.items():
        print(f"{cfg:<13} {v['n_runs']:>4}  {v['median_ms_median']:>9.1f}  "
              f"{v['p50_ms']:>6.1f}/{v['p95_ms']:<6.1f} {v['samples_per_s']:>9.2f}  "
              f"{v.get('time_vs_native_pct', 0):>+13.1f}%  {v.get('throughput_vs_native_pct', 0):>+9.1f}%")
    print("saved", a.out)


if __name__ == "__main__":
    main()

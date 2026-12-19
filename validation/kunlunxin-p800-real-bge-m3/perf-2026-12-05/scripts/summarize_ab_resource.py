#!/usr/bin/env python3
"""Summarize one A/B run: host RSS peak, xpu-smi used-memory peak, steps."""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rss", required=True)
    ap.add_argument("--mem", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rss = []
    if os.path.exists(a.rss):
        for line in open(a.rss, errors="replace"):
            parts = line.split()
            if len(parts) == 2:
                try:
                    rss.append((float(parts[0]), int(parts[1])))
                except ValueError:
                    pass
    rss_vals = [v for _, v in rss if v > 0]
    mem_used = []
    mem_proc = []
    if os.path.exists(a.mem):
        for line in open(a.mem, errors="replace"):
            m = re.search(r"\|\s*(\d+)MiB\s*/\s*98304MiB\s*\|", line)
            if m:
                mem_used.append(int(m.group(1)))
            m2 = re.search(r"python3\s+(\d+)MiB\s*\|", line)
            if m2:
                mem_proc.append(int(m2.group(1)))
    steps = []
    if os.path.exists(a.log):
        for line in open(a.log, errors="replace"):
            m = re.search(r"^\s*([\d.]+)\s+.*epoch=1 optimizer_step=(\d+)\b", line)
            if m:
                steps.append((float(m.group(1)), int(m.group(2))))
    rec = {
        "rss_samples": len(rss),
        "host_rss_peak_kb": max(rss_vals) if rss_vals else None,
        "host_rss_peak_gib": round(max(rss_vals) / 1024 / 1024, 3) if rss_vals else None,
        "host_rss_median_kb": round(statistics.median(rss_vals), 1) if rss_vals else None,
        "device_mem_samples": len(mem_used),
        "device_used_peak_mib": max(mem_used) if mem_used else None,
        "device_used_peak_gb": round(max(mem_used) * 1048576 / 1e9, 3) if mem_used else None,
        "device_used_peak_gib": round(max(mem_used) / 1024, 3) if mem_used else None,
        "device_process_peak_mib": max(mem_proc) if mem_proc else None,
        "optimizer_step_count": len(steps),
        "first_optimizer_step": steps[0][1] if steps else None,
        "last_optimizer_step": steps[-1][1] if steps else None,
        "note": "host RSS sampled 0.5s from /proc for trainer/torchrun commands matching the run config; device used memory sampled ~2s by xpu-smi",
    }
    json.dump(rec, open(a.out, "w"), indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()

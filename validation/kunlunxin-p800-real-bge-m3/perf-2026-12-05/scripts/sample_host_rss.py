#!/usr/bin/env python3
"""Sample summed VmRSS (kB) of the trainer/torchrun processes for one run config.

Usage: sample_host_rss.py <config_path_substring> <out_file> [interval_seconds]
Writes "<epoch_seconds> <sum_rss_kb>" lines. Excludes itself. The runner kills
this process after the trainer exits; this is external measurement and does
not modify the candidate execution path.
"""
from __future__ import annotations

import os
import sys
import time

pattern = sys.argv[1]
out_path = sys.argv[2]
interval = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
self_pid = os.getpid()
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)


def sample_kb():
    total = 0
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == self_pid:
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if pattern not in cmd or "sample_host_rss.py" in cmd:
            continue
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
                        pids.append(pid)
                        break
        except OSError:
            pass
    return total, pids


with open(out_path, "a") as f:
    while True:
        ts = time.time()
        total, pids = sample_kb()
        f.write(f"{ts:.3f} {total}\n")
        f.flush()
        time.sleep(interval)

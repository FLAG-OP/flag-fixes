#!/usr/bin/env python3
"""Capture device occupancy and concurrent-task context around one A/B run."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import time


def cmd_out(argv, timeout=20):
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as exc:  # noqa: BLE001
        return f"ERROR {type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--card", type=int, required=True)
    a = ap.parse_args()
    card = a.card
    xpu_card = cmd_out(["xpu-smi", "-i", str(card)])
    if not xpu_card.strip() or xpu_card.startswith("ERROR"):
        xpu_card = cmd_out(["xpu-smi"])
    xpu_all = cmd_out(["xpu-smi"])
    ps = cmd_out(["ps", "-eo", "pid,ppid,stat,etime,pcpu,pmem,args"])
    other = []
    for line in ps.splitlines():
        if any(tok in line for tok in ("train_retrieval", "dense_c2_collect", "EngineCore", "auto_c2_watch")):
            if "capture_device_context.py" in line or "ps -eo" in line:
                continue
            other.append(line[:400])
    watcher_tail = []
    wp = "/tmp/opencode/p800-work/scratch/watcher_out.log"
    if os.path.exists(wp):
        try:
            watcher_tail = open(wp, errors="replace").read().splitlines()[-8:]
        except OSError:
            pass
    try:
        loadavg = open("/proc/loadavg").read().strip()
    except OSError:
        loadavg = None
    rec = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "epoch": time.time(),
        "card": card,
        "loadavg": loadavg,
        "xpu_smi_card": xpu_card.strip().splitlines(),
        "xpu_smi_all": xpu_all.strip().splitlines(),
        "related_processes": other,
        "watcher_tail": watcher_tail,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

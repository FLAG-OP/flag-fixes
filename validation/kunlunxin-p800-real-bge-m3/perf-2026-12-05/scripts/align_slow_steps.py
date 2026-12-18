#!/usr/bin/env python3
"""Align observed slow steps with sanitized external watcher event timestamps.

Inputs:
  --summary: long-window summary.json (contains per-run intervals_ms)
  --logdir: directory with <run_name>_r1.log (external timestamps per optimizer step)
  --events: sanitized JSONL (utc_time or epoch, optional card/exit_code)
  --root: optional root dir containing run metadata (for input-fingerprint lengths)
Outputs JSON with slow-step alignment counts, slow-step details, event-excluded
diagnostic (post-hoc only), and device/host resource ranges.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import statistics

EVENT_RE_LOOSE = re.compile(r"^\s*(\d+\.\d+)\s+.*epoch=1 optimizer_step=(\d+)\b")


def parse_step_times(log_path):
    rows = []
    for ln in open(log_path, errors="replace"):
        m = EVENT_RE_LOOSE.search(ln)
        if m:
            rows.append((int(m.group(2)), float(m.group(1))))
    if [s for s, _ in rows] != list(range(1, 56)):
        raise SystemExit(f"{log_path}: expected optimizer steps 1..55, got {len(rows)}")
    return dict(rows)


def parse_events(path):
    events = []
    for line in open(path):
        if not line.strip():
            continue
        d = json.loads(line)
        if "epoch" in d:
            ts = float(d["epoch"])
        else:
            txt = d.get("utc_time") or d.get("timestamp_utc")
            if txt.endswith("Z"):
                txt = txt[:-1] + "+00:00"
            ts = datetime.datetime.fromisoformat(txt).timestamp()
        events.append({"ts": ts, **d})
    return events


def input_lengths(root, run_name, step):
    candidates = [
        os.path.join(root, run_name, "r1", "input-fingerprint.json"),
        os.path.join(root, "runs", run_name, "input-fingerprint.json"),
    ]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if not path:
        return None
    fp = json.load(open(path))
    recs = (fp.get("steps") or {}).get(str(step))
    if not recs:
        return None
    total = 0
    maxlen = 0
    for rec in recs:
        for field in rec.get("fields", {}).values():
            total += int(field.get("padded_length", 0))
            maxlen = max(maxlen, int(field.get("padded_length", 0)))
    return {"input_sum_padded": total, "input_max_padded": maxlen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--threshold-ms", type=float, default=3300.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    summary = json.load(open(a.summary))
    runs = summary["runs"]
    events = parse_events(a.events)
    pair_defs = list(summary.get("pairs", {}).keys())
    run_to_pair = {}
    for pair, info in summary["pairs"].items():
        run_to_pair[info["on_run"]] = pair
        run_to_pair[info["off_run"]] = pair
    step_events = {}
    all_records = []
    for name, rec in runs.items():
        ts = parse_step_times(os.path.join(a.logdir, f"{name}_r1.log"))
        rows = []
        for i, wall in enumerate(rec["intervals_ms"]):
            step = 6 + i
            t0, t1 = ts[step - 1], ts[step]
            overlap = [e for e in events if t0 - 1.0 <= e["ts"] <= t1 + 1.0]
            info = {
                "run": name, "pair": run_to_pair.get(name), "mode": rec["mode"],
                "optimizer_step": step, "timed_step_index": i + 1,
                "wall_ms": wall, "start_epoch": t0, "end_epoch": t1,
                "watcher_events_within_1s": [
                    {
                        "offset_s": round(e["ts"] - t0, 2),
                        "utc_time": e.get("utc_time") or datetime.datetime.fromtimestamp(
                            e["ts"], datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "card": e.get("card"), "exit_code": e.get("exit_code"),
                    }
                    for e in overlap
                ],
            }
            if a.root:
                lengths = input_lengths(a.root, name, step)
                if lengths:
                    info.update(lengths)
            rows.append(info)
        step_events[name] = rows
        all_records.extend(rows)
    slow = [x for x in all_records if x["wall_ms"] > a.threshold_ms]
    overlap_records = [x for x in all_records if x["watcher_events_within_1s"]]
    slow_by_mode = {m: sum(1 for x in slow if x["mode"] == m) for m in ("on", "off")}
    slow_overlap_by_mode = {
        m: sum(1 for x in slow if x["mode"] == m and x["watcher_events_within_1s"])
        for m in ("on", "off")
    }
    overlap_by_mode = {
        m: sum(1 for x in overlap_records if x["mode"] == m) for m in ("on", "off")
    }
    slow_without = [x for x in slow if not x["watcher_events_within_1s"]]
    # Event-excluded diagnostic at matched step indices (both arms kept).
    diag = {"kept_steps_per_pair": {}, "on_sum_ms": 0.0, "off_sum_ms": 0.0}
    on_keep_all, off_keep_all = [], []
    pair_deltas = {}
    for pair, info in summary["pairs"].items():
        on_rows = step_events[info["on_run"]]
        off_rows = step_events[info["off_run"]]
        keep = [i for i in range(50)
                if not on_rows[i]["watcher_events_within_1s"]
                and not off_rows[i]["watcher_events_within_1s"]]
        diag["kept_steps_per_pair"][pair] = len(keep)
        on_vals = [on_rows[i]["wall_ms"] for i in keep]
        off_vals = [off_rows[i]["wall_ms"] for i in keep]
        on_sum, off_sum = sum(on_vals), sum(off_vals)
        diag["on_sum_ms"] += on_sum
        diag["off_sum_ms"] += off_sum
        on_keep_all.extend(on_vals)
        off_keep_all.extend(off_vals)
        pair_deltas[pair] = round((on_sum - off_sum) / off_sum * 100.0, 2)
    diffs = [a - b for a, b in zip(on_keep_all, off_keep_all)]
    diag.update({
        "criterion": "exclude a paired step if EITHER arm interval overlaps any sanitized watcher gate-failure event within ±1s (same step indices retained across arms)",
        "kept_steps_total": len(diffs),
        "on_faster_steps": sum(1 for x in diffs if x < 0),
        "on_sum_ms": round(diag["on_sum_ms"], 1),
        "off_sum_ms": round(diag["off_sum_ms"], 1),
        "delta_pct": round((diag["on_sum_ms"] - diag["off_sum_ms"]) / diag["off_sum_ms"] * 100.0, 2),
        "paired_diff_median_ms": round(statistics.median(diffs), 2) if diffs else None,
        "pair_delta_pct": pair_deltas,
        "note": "post-hoc diagnostic only; primary retains all 150 paired steps; do not use as primary acceptance result",
    })
    slow_lens = [x["input_sum_padded"] for x in slow if "input_sum_padded" in x]
    normal_lens = [x["input_sum_padded"] for x in all_records
                   if x["wall_ms"] <= a.threshold_ms and "input_sum_padded" in x]
    out = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_summary": a.summary,
        "events_excerpt": a.events,
        "alignment_script": "scripts/align_slow_steps.py",
        "slow_threshold_ms": a.threshold_ms,
        "slow_steps_total": len(slow),
        "slow_on": slow_by_mode["on"],
        "slow_off": slow_by_mode["off"],
        "slow_steps_overlapping_event_1s": sum(1 for x in slow if x["watcher_events_within_1s"]),
        "slow_overlap_by_mode": slow_overlap_by_mode,
        "slow_off_not_overlapping_event": len([x for x in slow_without if x["mode"] == "off"]),
        "slow_without_event": [
            {"run": x["run"], "mode": x["mode"], "optimizer_step": x["optimizer_step"], "wall_ms": x["wall_ms"]}
            for x in slow_without
        ],
        "steps_overlapping_event_1s": len(overlap_records),
        "overlap_steps_by_mode": overlap_by_mode,
        "overlap_steps_slow": sum(1 for x in overlap_records if x["wall_ms"] > a.threshold_ms),
        "overlap_steps_slow_by_mode": {
            m: sum(1 for x in overlap_records if x["mode"] == m and x["wall_ms"] > a.threshold_ms)
            for m in ("on", "off")
        },
        "slow_steps": slow,
        "overlap_steps": [
            {k: v for k, v in x.items() if k != "watcher_events_within_1s"}
            | {"watcher_events_within_1s": x["watcher_events_within_1s"]}
            for x in overlap_records
        ],
        "input_padded_sum_slow_mean": round(statistics.mean(slow_lens), 1) if slow_lens else None,
        "input_padded_sum_slow_median": statistics.median(slow_lens) if slow_lens else None,
        "input_padded_sum_normal_mean": round(statistics.mean(normal_lens), 1) if normal_lens else None,
        "input_padded_sum_normal_median": statistics.median(normal_lens) if normal_lens else None,
        "run_resources": {
            name: {
                "host_rss_peak_kb": rec["resource"].get("host_rss_peak_kb"),
                "device_used_peak_mib": rec["resource"].get("device_used_peak_mib"),
            }
            for name, rec in runs.items()
        },
        "event_excluded_diagnostic_not_primary": diag,
    }
    # Conclusion is generated from THIS round's own events and slow-step stats
    # (review round-4 P3: never carry a fixed v3 sentence into another round).
    total_paired = 50 * len(summary["pairs"])
    slow_total = out["slow_steps_total"]
    overlap_total = out["steps_overlapping_event_1s"]
    if slow_total == 0:
        out["conclusion"] = (
            f"No slow steps (>= {a.threshold_ms:.0f} ms) in this window: all "
            f"{total_paired} paired steps retained; no watcher-event overlap to attribute."
        )
    else:
        parts = [f"{slow_total} slow step(s) (>= {a.threshold_ms:.0f} ms): "
                 f"on={out['slow_on']}, off={out['slow_off']}"]
        if overlap_total > 0:
            parts.append(
                f"{overlap_total} steps overlap external watcher events within ±1s "
                f"(slow overlap: on={out['overlap_steps_slow_by_mode'].get('on', 0)}, "
                f"off={out['overlap_steps_slow_by_mode'].get('off', 0)}); high correlation, "
                "causality pending an isolated control"
            )
        else:
            parts.append("no overlap with recorded external watcher events in this window")
        if slow_without:
            parts.append(f"{len(slow_without)} slow step(s) have no overlapping event "
                         "(intrinsic, unattributed)")
        if diag:
            parts.append("the event-excluded result is diagnostic only and relies on the "
                         "sanitized server-local watcher log excerpt alongside this analysis")
        parts.append(f"all {total_paired} paired steps retained")
        out["conclusion"] = "; ".join(parts) + "."
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({
        k: out[k] for k in (
            "slow_steps_total", "slow_on", "slow_off",
            "slow_steps_overlapping_event_1s", "slow_overlap_by_mode",
            "slow_off_not_overlapping_event", "overlap_steps_by_mode",
            "overlap_steps_slow", "overlap_steps_slow_by_mode",
            "event_excluded_diagnostic_not_primary",
        )
    }, indent=1))


if __name__ == "__main__":
    main()

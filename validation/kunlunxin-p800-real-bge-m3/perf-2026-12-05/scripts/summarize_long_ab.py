#!/usr/bin/env python3
"""Analyze and validate the fixed long-window single-card A/B.

By default validates v3 archive (Dec 16) or any prefix via --prefix.  If any
required plan/step/input/switch/source/exit validation fails, writes an INVALID
report with explicit failures and affected pairs, omits aggregate/pair gains,
and returns nonzero.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import statistics
import sys


def pair_defs(prefix):
    return [
        ("pair1", "on->off", f"{prefix}_on_p1", f"{prefix}_off_p1"),
        ("pair2", "off->on", f"{prefix}_on_p2", f"{prefix}_off_p2"),
        ("pair3", "on->off", f"{prefix}_on_p3", f"{prefix}_off_p3"),
    ]


def run_names(prefix):
    return [n for _, _, on, off in pair_defs(prefix) for n in (on, off)]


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
        raise ValueError(f"expected optimizer steps 1..55, got {len(steps)} ({steps[:3]}...{steps[-3:]})")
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
    inproc_path = os.path.join(cfg_dir, "inproc_evidence.json")
    inproc = json.load(open(inproc_path)) if os.path.exists(inproc_path) else None
    mode = "on" if "_on_" in name else "off"
    expected_switches = {
        "FLAGSCALE_PINNED_H2D": mode == "on",
        "FLAGSCALE_FAST_ATTN_MASK": mode == "on",
        "FLAGSCALE_DEFER_LOSS_SYNC": mode == "on",
        "FLAGSCALE_STRICT_STATS": False,
    }
    snapshot = env.get("switch_snapshot") or {}
    bad_switchkeys = [
        k for k, v in expected_switches.items()
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get(k), dict)
        or snapshot.get(k, {}).get("parsed") is not v
    ]
    switches_ok = all(
        isinstance(snapshot, dict) and isinstance(snapshot.get(k), dict)
        and snapshot.get(k, {}).get("parsed") is v
        for k, v in expected_switches.items()
    )
    loaded = env.get("loaded_module_files") or {}
    source = env.get("source_sha256") or {}
    rel_by_mod = {
        "flagscale.train.train_retrieval": "flagscale/train/train_retrieval.py",
        "flagscale.models.retrieval.transformer_encoder": "flagscale/models/retrieval/transformer_encoder.py",
        "flagscale.train.losses.retrieval": "flagscale/train/losses/retrieval.py",
    }
    loaded_hashes = {}
    loaded_matches = True
    missing_source_keys = []
    for mod, rel in rel_by_mod.items():
        item = loaded.get(mod)
        loaded_hashes[mod] = None if not isinstance(item, dict) else item.get("sha256")
        if not source.get(rel):
            missing_source_keys.append(rel)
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
        "switches_bad_keys": bad_switchkeys,
        "source_sha256": source,
        "missing_source_keys": missing_source_keys,
        "loaded_hashes": loaded_hashes,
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
        "inproc_evidence": inproc,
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


def validate_plan(plan, pairs, failures, affected_pairs):
    if not isinstance(plan, dict):
        failures.append("plan missing/not a JSON object")
        affected_pairs.update(p for p, _, _, _ in pairs)
        return
    fixed = plan.get("fixed_conditions")
    if not isinstance(fixed, dict):
        failures.append("plan fixed_conditions missing/not object")
        affected_pairs.update(p for p, _, _, _ in pairs)
        fixed = {}
    expected_fixed = {
        "card": 3, "batch_size": 10, "gradient_accumulation_steps": 4,
        "seed": 42, "max_samples": 2200, "expected_optimizer_steps": 55,
        "eval_max_samples": 256,
    }
    for k, v in expected_fixed.items():
        if fixed.get(k) != v:
            failures.append(f"plan fixed_conditions.{k}={fixed.get(k)!r} != expected {v!r}")
            affected_pairs.update(p for p, _, _, _ in pairs)
    for k in ("fixed_conditions", "schedule", "window_rule", "retention_rule"):
        if not plan.get(k):
            failures.append(f"plan required field {k} missing/empty")
            affected_pairs.update(p for p, _, _, _ in pairs)
    if fixed and not fixed.get("entry"):
        failures.append("plan fixed_conditions.entry missing/empty")
        affected_pairs.update(p for p, _, _, _ in pairs)
    sched = plan.get("schedule")
    expected_sched = [
        {"pair": pair, "order": order,
         "runs": [on, off] if order == "on->off" else [off, on]}
        for pair, order, on, off in pairs
    ]
    if sched != expected_sched:
        failures.append("plan schedule differs from fixed pair/order/run schedule")
        affected_pairs.update(p for p, _, _, _ in pairs)


def summarize_records(run_recs, full_wall, plan, prefix="v3", require_inproc=False):
    """Validate records first; return (rc, result_dict).

    On validation failure result_dict has valid=False, failures and affected
    pairs/runs, and no pairs/aggregate primary performance fields.
    """
    pairs_def = pair_defs(prefix)
    names = run_names(prefix)
    pair_by_run = {}
    for pair, _order, on, off in pairs_def:
        pair_by_run[on] = pair
        pair_by_run[off] = pair
    failures = []
    affected_runs = set()
    affected_pairs = set()

    def add_fail(msg, runs=None, pairs=None):
        failures.append(msg)
        if runs:
            affected_runs.update(runs)
            for r in runs:
                if r in pair_by_run:
                    affected_pairs.add(pair_by_run[r])
        if pairs:
            affected_pairs.update(pairs)

    validate_plan(plan, pairs_def, failures, affected_pairs)
    validations = {
        "plan_required_fields_and_schedule": not any("plan " in f for f in failures),
    }
    # Attach full_wall from file only if record lacks it; validate record's own
    # value (so both file mutation and run_records mutation are caught).
    for name in names:
        rec = run_recs.get(name)
        if not isinstance(rec, dict):
            add_fail(f"run {name} record missing/not object", [name])
            continue
        if rec.get("full_wall") is None:
            rec["full_wall"] = full_wall.get(name)
        fw_file = full_wall.get(name) if isinstance(full_wall, dict) else None
        if rec.get("full_wall") is None:
            rec["full_wall"] = fw_file
        elif isinstance(fw_file, dict) and isinstance(rec.get("full_wall"), dict):
            if rec["full_wall"].get("rc") != fw_file.get("rc") or rec["full_wall"].get("wall_s") != fw_file.get("wall_s"):
                add_fail(
                    f"run {name} full_wall mismatch between record (rc={rec['full_wall'].get('rc')!r}, wall_s={rec['full_wall'].get('wall_s')!r}) "
                    f"and full_wall.jsonl (rc={fw_file.get('rc')!r}, wall_s={fw_file.get('wall_s')!r})",
                    [name],
                )
        fw = rec.get("full_wall")
        rec["full_wall_s"] = fw.get("wall_s") if isinstance(fw, dict) else None
        if not isinstance(fw, dict):
            add_fail(f"run {name} full_wall missing/untested", [name])
        else:
            rc = fw.get("rc")
            if not (isinstance(rc, int) and not isinstance(rc, bool) and rc == 0):
                add_fail(f"run {name} full_wall rc={rc!r} (expected 0); affected pair {pair_by_run.get(name)}", [name])
            if not isinstance(fw.get("wall_s"), (int, float)) or isinstance(fw.get("wall_s"), bool):
                add_fail(f"run {name} full_wall wall_s missing/invalid: {fw.get('wall_s')!r}", [name])
        if rec.get("optimizer_steps") != 55 or rec.get("timed_steps") != 50 or not isinstance(rec.get("intervals_ms"), list) or len(rec.get("intervals_ms")) != 50:
            add_fail(
                f"run {name} step counts invalid: optimizer_steps={rec.get('optimizer_steps')!r}, "
                f"timed_steps={rec.get('timed_steps')!r}, intervals={len(rec.get('intervals_ms') or [])}",
                [name],
            )
        fp = rec.get("input_fingerprint") if isinstance(rec.get("input_fingerprint"), dict) else {}
        if not isinstance(fp.get("all_steps_sha16"), str) or not fp.get("all_steps_sha16"):
            add_fail(f"run {name} input fingerprint all_steps_sha16 missing/untested", [name])
        if fp.get("steps_recorded") != 55 or fp.get("micro_batches_recorded") != 220:
            add_fail(
                f"run {name} input fingerprint counts invalid: steps_recorded={fp.get('steps_recorded')!r}, "
                f"micro_batches_recorded={fp.get('micro_batches_recorded')!r}",
                [name],
            )
        if not isinstance(fp.get("step_hashes"), dict) or len(fp.get("step_hashes") or {}) != 55:
            add_fail(f"run {name} input fingerprint step_hashes missing/invalid (expected 55)", [name])
        # switches
        mode_on = "_on_" in name
        expected_switches = {
            "FLAGSCALE_PINNED_H2D": mode_on,
            "FLAGSCALE_FAST_ATTN_MASK": mode_on,
            "FLAGSCALE_DEFER_LOSS_SYNC": mode_on,
            "FLAGSCALE_STRICT_STATS": False,
        }
        snap = rec.get("switch_snapshot")
        bad = []
        if isinstance(snap, dict):
            for k, v in expected_switches.items():
                node = snap.get(k)
                if not isinstance(node, dict) or node.get("parsed") is not v:
                    bad.append(k)
        else:
            bad = list(expected_switches)
        if rec.get("switches_ok") is not True or bad:
            which = ", ".join(bad) if bad else ", ".join(expected_switches)
            add_fail(
                f"run {name} switch validation failed (switches_ok={rec.get('switches_ok')!r}; "
                f"switch(es): {which}; expected {expected_switches})",
                [name],
            )
        # source/loaded modules
        src = rec.get("source_sha256") if isinstance(rec.get("source_sha256"), dict) else {}
        missing_src = rec.get("missing_source_keys") or []
        required_src = [
            "flagscale/train/train_retrieval.py",
            "flagscale/models/retrieval/transformer_encoder.py",
            "flagscale/train/losses/retrieval.py",
        ]
        bad_src = [k for k in required_src if not isinstance(src.get(k), str) or not re.fullmatch(r"[0-9a-f]{64}", src.get(k, ""))]
        if missing_src or bad_src:
            add_fail(f"run {name} source_sha256 missing/invalid for {sorted(set(bad_src) | set(missing_src))}", [name])
        if rec.get("loaded_matches_tree") is not True:
            add_fail(f"run {name} loaded module hashes do not match tree/source_sha256", [name])
        # resources required for memory peak reporting
        res = rec.get("resource") if isinstance(rec.get("resource"), dict) else {}
        if not isinstance(res.get("host_rss_peak_kb"), (int, float)) or res.get("host_rss_peak_kb") in (None, 0):
            add_fail(f"run {name} resource host_rss_peak_kb missing/invalid", [name])
        if not isinstance(res.get("device_used_peak_mib"), (int, float)) or res.get("device_used_peak_mib") in (None, 0):
            add_fail(f"run {name} resource device_used_peak_mib missing/invalid", [name])
        # plan card check
        if isinstance(plan, dict) and isinstance(plan.get("fixed_conditions"), dict):
            pcard = plan["fixed_conditions"].get("card")
            if pcard is not None and str(rec.get("card")) != str(pcard):
                add_fail(f"run {name} card={rec.get('card')!r} != plan card {pcard!r}", [name])

    # Cross-run input fingerprints and step-hash equality.
    def majority_expected(vals):
        vals = [v for v in vals if isinstance(v, str) and v]
        if not vals:
            return None
        return collections.Counter(vals).most_common(1)[0][0]

    fp_hashes = {n: ((run_recs.get(n) or {}).get("input_fingerprint") or {}).get("all_steps_sha16") for n in names}
    expected_fp = majority_expected(list(fp_hashes.values()))
    for n in names:
        if fp_hashes[n] and expected_fp and fp_hashes[n] != expected_fp:
            add_fail(
                f"run {n} input fingerprint all_steps_sha16 mismatch: got {fp_hashes[n]!r}, expected majority {expected_fp!r}; affected pair {pair_by_run.get(n)}",
                [n],
            )
    fp_dicts = {n: ((run_recs.get(n) or {}).get("input_fingerprint") or {}).get("step_hashes") for n in names}
    base_dict = next((v for v in fp_dicts.values() if isinstance(v, dict) and len(v) == 55), None)
    for n in names:
        if isinstance(base_dict, dict) and fp_dicts[n] != base_dict:
            add_fail(
                f"run {n} input fingerprint step_hashes differ from other runs; affected pair {pair_by_run.get(n)}",
                [n],
            )
    # Loss/lr equality.
    losses = {n: (run_recs.get(n) or {}).get("losses_6dp") for n in names}
    lrs = {n: (run_recs.get(n) or {}).get("lrs") for n in names}
    base_loss, base_lr = losses.get(names[0]), lrs.get(names[0])
    for n in names[1:]:
        if losses.get(n) != base_loss:
            add_fail(f"run {n} window_loss sequence differs from {names[0]}", [n])
        if lrs.get(n) != base_lr:
            add_fail(f"run {n} lr sequence differs from {names[0]}", [n])
    # Metrics/train-val-test config equality.
    metrics0 = (run_recs.get(names[0]) or {}).get("metrics")
    for n in names[1:]:
        if (run_recs.get(n) or {}).get("metrics") != metrics0:
            add_fail(f"run {n} metrics/config differs from {names[0]}", [n])
    # Cross-run source hashes.
    src_hashes = {n: (run_recs.get(n) or {}).get("source_sha256") for n in names}
    src0 = src_hashes.get(names[0])
    for n in names[1:]:
        if src_hashes.get(n) != src0:
            add_fail(f"run {n} source_sha256 differs from {names[0]}", [n])

    # Optional/required in-process evidence validation (isolated retest).
    inproc_present = all(isinstance((run_recs.get(n) or {}).get("inproc_evidence"), dict) for n in names)
    if require_inproc and not inproc_present:
        missing = [n for n in names if not isinstance((run_recs.get(n) or {}).get("inproc_evidence"), dict)]
        add_fail(f"in-process evidence missing for runs: {missing}", missing)
    inproc_hashes = {}
    if inproc_present:
        parsed_expected = {
            "FLAGSCALE_PINNED_H2D": None,
            "FLAGSCALE_FAST_ATTN_MASK_encoder": None,
            "FLAGSCALE_FAST_ATTN_MASK_losses": None,
            "FLAGSCALE_DEFER_LOSS_SYNC": None,
            "FLAGSCALE_STRICT_STATS": False,
        }
        for n in names:
            ip = (run_recs[n].get("inproc_evidence") or {})
            if ip.get("status") != "completed":
                add_fail(f"run {n} in-process evidence status={ip.get('status')!r} error={ip.get('error')!r}", [n])
            if ip.get("steps_recorded") != 55 or ip.get("raw_calls_total") != 220 or ip.get("move_calls_total") != 1100:
                add_fail(
                    f"run {n} in-process evidence counts invalid: steps={ip.get('steps_recorded')!r}, "
                    f"raw_calls={ip.get('raw_calls_total')!r}, move_calls={ip.get('move_calls_total')!r}",
                    [n],
                )
            steps_map = ip.get("steps") if isinstance(ip.get("steps"), dict) else {}
            bad_steps = [k for k, v in steps_map.items()
                         if not isinstance(v, dict) or v.get("raw_count") != 4 or v.get("feature_count") != 20]
            if len(steps_map) != 55 or bad_steps:
                add_fail(f"run {n} in-process per-step evidence invalid (steps={len(steps_map)}, bad={bad_steps[:3]})", [n])
            on = "_on_" in n
            exp_parsed = dict(parsed_expected)
            for k in ("FLAGSCALE_PINNED_H2D", "FLAGSCALE_FAST_ATTN_MASK_encoder", "FLAGSCALE_FAST_ATTN_MASK_losses", "FLAGSCALE_DEFER_LOSS_SYNC"):
                exp_parsed[k] = on
            got_parsed = ip.get("parsed_switches") if isinstance(ip.get("parsed_switches"), dict) else {}
            bad_ps = [k for k, v in exp_parsed.items() if got_parsed.get(k) is not v]
            if bad_ps:
                add_fail(f"run {n} in-process parsed_switches mismatch for {bad_ps}: observed {got_parsed}", [n])
            loaded = ip.get("loaded_modules") if isinstance(ip.get("loaded_modules"), dict) else {}
            src = (run_recs[n].get("source_sha256") or {})
            for mod, rel in (
                ("flagscale.train.train_retrieval", "flagscale/train/train_retrieval.py"),
                ("flagscale.models.retrieval.transformer_encoder", "flagscale/models/retrieval/transformer_encoder.py"),
                ("flagscale.train.losses.retrieval", "flagscale/train/losses/retrieval.py"),
            ):
                got = (loaded.get(mod) or {}).get("sha256") if isinstance(loaded.get(mod), dict) else None
                if got != src.get(rel):
                    add_fail(f"run {n} in-process loaded module hash mismatch for {mod}: got {got!r}, source {src.get(rel)!r}", [n])
            # deep validation of the in-process per-step details (review
            # round-4 P2): recompute each step's sha from raw/feature digests
            # using the collector's exact serialization, verify the declared
            # step_hashes and all_steps_sha16, and require steps 1..55 with
            # 4 raw + 20 feature entries per step. Absence of any field is a
            # failure — missing data can never satisfy an equality check.
            steps_map_full = ip.get("steps") if isinstance(ip.get("steps"), dict) else {}
            if require_inproc:
                declared_numbers = sorted((k for k in steps_map_full if isinstance(k, str) and k.isdigit()), key=int)
                if declared_numbers != [str(i) for i in range(1, 56)]:
                    add_fail(
                        f"run {n} in-process steps must be exactly 1..55 "
                        f"(got {len(declared_numbers)} numeric steps, "
                        f"first={declared_numbers[:1]}, last={declared_numbers[-1:]})",
                        [n],
                    )
                recomputed = {}
                for k in declared_numbers:
                    v = steps_map_full.get(k)
                    if not isinstance(v, dict):
                        add_fail(
                            f"run {n} in-process step {k} evidence is not an object "
                            f"(got {type(v).__name__!r}) — dependent checks skipped for this step",
                            [n],
                        )
                        continue
                    raw = v.get("raw_batch_digests")
                    feats = v.get("feature_digests")
                    declared_sha = v.get("step_sha16")
                    if not isinstance(raw, list) or len(raw) != 4:
                        add_fail(f"run {n} in-process step {k} raw_batch_digests must have 4 entries (got {len(raw) if isinstance(raw, list) else 'non-list'})", [n])
                    if not isinstance(feats, list) or len(feats) != 20:
                        add_fail(f"run {n} in-process step {k} feature_digests must have 20 entries (got {len(feats) if isinstance(feats, list) else 'non-list'})", [n])
                    if not isinstance(raw, list) or not isinstance(feats, list):
                        continue
                    if len(raw) != v.get("raw_count") or len(feats) != v.get("feature_count"):
                        add_fail(
                            f"run {n} in-process step {k} declared counts disagree with details "
                            f"(raw_count={v.get('raw_count')!r} vs len {len(raw)}, "
                            f"feature_count={v.get('feature_count')!r} vs len {len(feats)})",
                            [n],
                        )
                    payload = {"raw_batch_digests": raw, "feature_digests": feats}
                    expect = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
                    recomputed[k] = expect
                    if declared_sha != expect:
                        add_fail(
                            f"run {n} in-process step {k} step_sha16 mismatch: "
                            f"declared {declared_sha!r}, recomputed from details {expect!r}",
                            [n],
                        )
                declared_hashes = ip.get("step_hashes")
                if not isinstance(declared_hashes, dict) or len(declared_hashes) != 55:
                    add_fail(
                        f"run {n} in-process step_hashes missing/invalid "
                        f"(expected 55 entries covering steps 1..55, got "
                        f"{len(declared_hashes) if isinstance(declared_hashes, dict) else declared_hashes!r})",
                        [n],
                    )
                declared_all = ip.get("all_steps_sha16")
                if declared_all is None:
                    # note: no [n] argument — a run name must not leak into
                    # affected_pairs; the pair mapping already covers the run
                    add_fail(
                        f"run {n} in-process all_steps_sha16 missing/untested "
                        f"(step_hashes also missing — evidence cannot be validated)",
                    )
                if isinstance(declared_hashes, dict):
                    for k, expect in recomputed.items():
                        got = declared_hashes.get(k)
                        if got != expect:
                            add_fail(
                                f"run {n} in-process step_hashes[{k}] mismatch: "
                                f"declared {got!r}, recomputed {expect!r}",
                                [n],
                            )
                    if declared_all is not None:
                        recomp_all = hashlib.sha256(
                            json.dumps(declared_hashes, sort_keys=True).encode()).hexdigest()[:16]
                        if declared_all != recomp_all:
                            add_fail(
                                f"run {n} in-process all_steps_sha16 mismatch: "
                                f"declared {declared_all!r}, recomputed {recomp_all!r}",
                                [n],
                            [n],
                        )
            inproc_hashes[n] = ip.get("all_steps_sha16")
        expected_ip = majority_expected(list(inproc_hashes.values()))
        for n in names:
            if inproc_hashes.get(n) != expected_ip:
                add_fail(f"run {n} in-process input fingerprint mismatch: got {inproc_hashes.get(n)!r}, expected {expected_ip!r}", [n])
        step_hashes_ip = {n: (run_recs[n]["inproc_evidence"] or {}).get("step_hashes") for n in names}
        base_ip_steps = step_hashes_ip.get(names[0])
        for n in names[1:]:
            if step_hashes_ip.get(n) != base_ip_steps:
                add_fail(f"run {n} in-process step_hashes differ from {names[0]}", [n])
    validations.update({
        "all_runs_rc0": not any("full_wall rc=" in f for f in failures),
        "all_runs_55_optimizer_steps": not any("step counts invalid" in f for f in failures),
        "all_runs_220_micro_batches_55_step_fingerprints": not any("input fingerprint counts invalid" in f for f in failures),
        "input_fingerprint_all_steps_sha16": fp_hashes,
        "input_fingerprint_step_hashes_equal_all_runs": not any("input fingerprint step_hashes differ" in f or "input fingerprint all_steps_sha16 mismatch" in f for f in failures),
        "input_fingerprint_all_runs_equal": not any("input fingerprint" in f for f in failures),
        "loss_lr_equal_all_runs": not any("window_loss sequence differs" in f or "lr sequence differs" in f for f in failures),
        "metrics_train_val_test_equal_all_runs": not any("metrics/config differs" in f for f in failures),
        "metrics_config_fields_equal_all_runs": not any("metrics/config differs" in f for f in failures),
        "source_hashes_equal_all_runs": not any("source_sha256 differs" in f for f in failures),
        "loaded_module_hashes_match_tree_all_runs": not any("loaded module hashes do not match" in f for f in failures),
        "switch_snapshots_correct_all_runs": not any("switch validation failed" in f for f in failures),
        "inprocess_evidence_required": require_inproc,
        "inprocess_evidence_present_all_runs": inproc_present,
        "inprocess_input_fingerprints_equal_all_runs": (not any("in-process" in f for f in failures)) if inproc_present else None,
    })
    if failures:
        result = {
            "label": f"strict_safe_host long-window A/B {prefix}",
            "valid": False,
            "verdict": "INVALID",
            "failures": failures,
            "affected_runs": sorted(affected_runs),
            "affected_pairs": sorted(affected_pairs),
            "validations": validations,
            "plan": plan,
        }
        return 1, result

    # All validations passed: compute pair summaries and primary aggregate.
    pairs = {}
    all_diffs = []
    all_on_steps = []
    all_off_steps = []
    for pair, order, on_name, off_name in pairs_def:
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
    off_names = [f"{prefix}_off_p1", f"{prefix}_off_p2", f"{prefix}_off_p3"]
    on_names = [f"{prefix}_on_p1", f"{prefix}_on_p2", f"{prefix}_on_p3"]
    off_sums_3 = [run_recs[n]["sum_ms"] for n in off_names]
    on_sums_3 = [run_recs[n]["sum_ms"] for n in on_names]
    off_sum_3 = sum(off_sums_3)
    on_sum_3 = sum(on_sums_3)
    off_wall_3 = [run_recs[n]["full_wall_s"] for n in off_names]
    on_wall_3 = [run_recs[n]["full_wall_s"] for n in on_names]
    off_rss = [run_recs[n]["resource"].get("host_rss_peak_kb") for n in off_names]
    on_rss = [run_recs[n]["resource"].get("host_rss_peak_kb") for n in on_names]
    off_mem = [run_recs[n]["resource"].get("device_used_peak_mib") for n in off_names]
    on_mem = [run_recs[n]["resource"].get("device_used_peak_mib") for n in on_names]
    off_medians = [run_recs[n]["median_ms"] for n in off_names]
    on_medians = [run_recs[n]["median_ms"] for n in on_names]
    summary = {
        "label": f"strict_safe_host long-window A/B {prefix}",
        "valid": True,
        "verdict": "VALID",
        "design": {
            "warmup_steps": 5, "timed_steps_per_run": 50, "timed_optimizer_steps": "6..55",
            "samples_per_run_timed": 2000, "pairs": 3, "runs": 6, "card": 3,
            "timed_values": "50 complete optimizer updates per run, 150 paired steps (6000 timed samples per arm)",
            "retention_rule": "all valid runs/steps retained; no outlier exclusion",
        },
        "validations": validations,
        "plan": plan,
        "runs": run_recs,
        "pairs": pairs,
        "aggregate": {
            "all_pairs_retained": len(pairs) == 3,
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
    return 0, summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="v3")
    ap.add_argument("--plan", default=None, help="plan JSON path (default <root>/long_ab_plan.json)")
    ap.add_argument("--require-inproc", action="store_true")
    args = ap.parse_args(argv)
    names = run_names(args.prefix)
    pairs_def = pair_defs(args.prefix)
    plan_path = args.plan or os.path.join(args.root, "long_ab_plan.json")
    try:
        plan = json.load(open(plan_path))
    except Exception as exc:
        plan = None
        plan_error = f"plan missing/unreadable at {plan_path}: {exc}"
    else:
        plan_error = None
    full_wall = {}
    full_wall_error = None
    try:
        for line in open(os.path.join(args.root, "full_wall.jsonl")):
            d = json.loads(line)
            full_wall[d.get("name")] = d
    except Exception as exc:
        full_wall_error = f"full_wall.jsonl unreadable at {args.root}: {exc}"
    run_recs = {}
    load_failures = []
    if plan_error:
        load_failures.append(plan_error)
    if full_wall_error:
        load_failures.append(full_wall_error)
    for name in names:
        try:
            run_recs[name] = run_stats(name, args.root, args.logdir)
        except Exception as exc:
            load_failures.append(f"run {name} failed to load: {type(exc).__name__}: {exc}")
            run_recs[name] = {"name": name, "mode": "on" if "_on_" in name else "off", "load_error": str(exc)}
    rc, result = summarize_records(run_recs, full_wall, plan, args.prefix, args.require_inproc)
    if load_failures:
        # Fold load errors into invalid result (if validation somehow passed).
        if rc == 0:
            pair_by_run = {n: p for p, _, on, off in pairs_def for n in (on, off)}
            affected = sorted({pair_by_run.get(n) for n in names if any(n in f for f in load_failures)})
            result = {
                "label": f"strict_safe_host long-window A/B {args.prefix}",
                "valid": False, "verdict": "INVALID",
                "failures": load_failures,
                "affected_runs": sorted(n for n in names if any(n in f for f in load_failures)),
                "affected_pairs": affected or [p for p, _, _, _ in pairs_def],
                "validations": result.get("validations", {}),
                "plan": plan,
            }
            rc = 1
        else:
            result["failures"] = load_failures + result.get("failures", [])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=1)
    if rc != 0:
        print(f"INVALID long-window A/B ({args.prefix}): {len(result.get('failures', []))} failure(s)")
        for f in result.get("failures", []):
            print("FAIL:", f)
        print("affected_runs:", result.get("affected_runs"), "affected_pairs:", result.get("affected_pairs"))
        print("saved invalid report", args.out, "(no aggregate/performance conclusion emitted)")
        return 1
    print(json.dumps(result["validations"], indent=1))
    print(json.dumps(result["aggregate"], indent=1)[:4000])
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

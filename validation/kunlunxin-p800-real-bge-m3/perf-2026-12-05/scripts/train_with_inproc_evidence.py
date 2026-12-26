#!/usr/bin/env python3
"""Run the real train_retrieval entry with in-process runtime evidence hooks.

Loads the original flagscale.train.train_retrieval module unchanged and invokes
its train(config).  Runtime-only wrappers record, inside this training process:
  - actual loaded module paths + file SHA256 for the three candidate modules
  - parsed switch constants from those modules and raw env values
  - raw training batch digests and CPU tokenized feature digests actually
    consumed at each optimizer step (grouped by LossWindow.flush boundaries)
Evidence is flushed to <config_dir>/inproc_evidence.json at process exit.

The wrappers do not alter tensors, losses, optimizer state, or control flow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import torch
from omegaconf import OmegaConf

import flagscale.models.retrieval.transformer_encoder as te_mod
import flagscale.train.losses.retrieval as loss_mod
import flagscale.train.train_retrieval as tr


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def module_info(mod):
    path = os.path.realpath(mod.__file__)
    return {"path": path, "sha256": sha256_file(path)}


def hash_tree(obj, h):
    if torch.is_tensor(obj):
        t = obj.detach().cpu().contiguous()
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    elif isinstance(obj, dict):
        for k in sorted(obj):
            h.update(str(k).encode())
            hash_tree(obj[k], h)
    elif isinstance(obj, (list, tuple)):
        h.update(b"[")
        for v in obj:
            hash_tree(v, h)
        h.update(b"]")
    elif isinstance(obj, (str, int, float, bool)) or obj is None:
        h.update(json.dumps(obj, ensure_ascii=False).encode())
    else:
        h.update(str(obj).encode())


def batch_digest(batch):
    h = hashlib.sha256()
    for k in sorted(batch):
        h.update(k.encode())
        h.update(json.dumps([str(x) for x in batch[k]], ensure_ascii=False).encode())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-file", required=True)
    args = ap.parse_args()
    config = OmegaConf.load(args.config_file)
    if not config.get("train"):
        raise ValueError("Configuration must contain a train section")
    out_path = os.environ.get("FLAGSCALE_INPROC_EVIDENCE_OUT") or os.path.join(
        os.path.dirname(os.path.abspath(args.config_file)), "inproc_evidence.json")
    state = {
        "raw_calls": [],
        "feat_calls": [],
        "steps": {},
        "in_train_loss": False,
        "move_calls_total": 0,
        "raw_calls_total": 0,
    }
    started = time.time()
    loaded = {
        "flagscale.train.train_retrieval": module_info(tr),
        "flagscale.models.retrieval.transformer_encoder": module_info(te_mod),
        "flagscale.train.losses.retrieval": module_info(loss_mod),
    }
    parsed_switches = {
        "FLAGSCALE_PINNED_H2D": bool(loss_mod._PINNED_H2D),
        "FLAGSCALE_FAST_ATTN_MASK_encoder": bool(te_mod._FAST_ATTN_MASK),
        "FLAGSCALE_FAST_ATTN_MASK_losses": bool(loss_mod._FAST_ATTN_MASK),
        "FLAGSCALE_DEFER_LOSS_SYNC": bool(tr._DEFER_LOSS_SYNC),
        "FLAGSCALE_STRICT_STATS": bool(tr._STRICT_STATS),
    }
    raw_env = {k: os.environ.get(k) for k in (
        "FLAGSCALE_PINNED_H2D", "FLAGSCALE_FAST_ATTN_MASK",
        "FLAGSCALE_DEFER_LOSS_SYNC", "FLAGSCALE_STRICT_STATS",
    )}
    orig_loss_for_batch = tr.loss_for_batch
    orig_move_features = loss_mod.move_features
    orig_flush = tr.LossWindow.flush

    def wrapped_loss_for_batch(model, processor, task, batch, device, temperature):
        in_train = bool(getattr(model, "training", False))
        if in_train:
            state["raw_calls"].append(batch_digest(batch))
            state["raw_calls_total"] += 1
            state["in_train_loss"] = True
            try:
                return orig_loss_for_batch(model, processor, task, batch, device, temperature)
            finally:
                state["in_train_loss"] = False
        return orig_loss_for_batch(model, processor, task, batch, device, temperature)

    def wrapped_move_features(features, device):
        if state["in_train_loss"]:
            h = hashlib.sha256()
            hash_tree(features, h)
            state["feat_calls"].append(h.hexdigest()[:16])
            state["move_calls_total"] += 1
        return orig_move_features(features, device)

    def wrapped_flush(self):
        out = orig_flush(self)
        raw = state["raw_calls"]
        feats = state["feat_calls"]
        if raw or feats:
            step_id = len(state["steps"]) + 1
            payload = {"raw_batch_digests": raw, "feature_digests": feats}
            step_sha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
            state["steps"][str(step_id)] = {
                "step": step_id,
                "raw_batch_digests": raw,
                "feature_digests": feats,
                "raw_count": len(raw),
                "feature_count": len(feats),
                "step_sha16": step_sha,
            }
            state["raw_calls"] = []
            state["feat_calls"] = []
        return out

    tr.loss_for_batch = wrapped_loss_for_batch
    loss_mod.move_features = wrapped_move_features
    tr.LossWindow.flush = wrapped_flush

    status = "completed"
    error = None
    try:
        tr.train(config)
    except BaseException as exc:  # noqa: BLE001 - preserve evidence even on failure
        status = "exception"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        steps = state["steps"]
        step_hashes = {k: v["step_sha16"] for k, v in steps.items()}
        all_steps_sha16 = hashlib.sha256(
            json.dumps(step_hashes, sort_keys=True).encode()).hexdigest()[:16]
        try:
            mask_stats = te_mod.fast_attn_mask_stats()
        except Exception as exc:  # noqa: BLE001
            mask_stats = {"error": str(exc)}
        try:
            pinned_stats = loss_mod.pinned_h2d_stats()
        except Exception as exc:  # noqa: BLE001
            pinned_stats = {"error": str(exc)}
        try:
            defer_stats = tr.defer_loss_stats()
        except Exception as exc:  # noqa: BLE001
            defer_stats = {"error": str(exc)}
        evidence = {
            "label": os.environ.get("FLAGSCALE_INPROC_LABEL"),
            "config": os.path.abspath(args.config_file),
            "pid": os.getpid(),
            "status": status,
            "error": error,
            "elapsed_s": round(time.time() - started, 3),
            "scope": "in-process training process (rank 0/local process); runtime wrappers only",
            "loaded_modules": loaded,
            "parsed_switches": parsed_switches,
            "raw_env": raw_env,
            "instrumentation": "hashes raw batch text + tokenized CPU feature tensors inside loss_for_batch/move_features; does not modify tensors/loss/optimizer/schedule",
            "expected_steps": 55,
            "steps_recorded": len(steps),
            "raw_calls_total": state["raw_calls_total"],
            "move_calls_total": state["move_calls_total"],
            "step_hashes": step_hashes,
            "all_steps_sha16": all_steps_sha16,
            "steps": steps,
            "mask_stats_final": mask_stats,
            "pinned_stats_final": pinned_stats,
            "defer_stats_final": defer_stats,
        }
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(evidence, f, indent=1)
        print("inproc evidence saved", out_path, "steps", len(steps), "all_steps", all_steps_sha16, flush=True)


if __name__ == "__main__":
    main()

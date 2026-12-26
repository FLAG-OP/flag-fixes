#!/usr/bin/env python3
"""Tokenized input fingerprint for one rank of the original trainer entry.

Matches the trainer's loader: build_split_loaders(..., seed=seed+rank),
dataset.set_epoch(1), batch_size from the config.  Hashes the token ids and
attention masks for every loaded batch (grouped by optimizer step using
gradient_accumulation_steps), with per-step hashes for easy cross-run checks.
"""
import argparse
import hashlib
import json
import math
import os

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--rank", type=int, default=0)
parser.add_argument("--world", type=int, default=1)
parser.add_argument("--out", required=True)
parser.add_argument("--batches", type=int, default=0,
                    help="max micro-batches to fingerprint; 0 derives from config max_samples/batch_size")
parser.add_argument("--measured-start", type=int, default=None,
                    help="ignored compatibility option; all steps are recorded")
a = parser.parse_args()

os.environ["RANK"] = str(a.rank)
os.environ["WORLD_SIZE"] = str(a.world)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from omegaconf import OmegaConf
from transformers import AutoTokenizer
from flagscale.train.datasets.retrieval import build_split_loaders

cfg = OmegaConf.load(a.config)
train = cfg.train
data = train.data
task = str(train.task)
seed = int(train.seed)
batch_size = int(train.batch_size)
accum = int(train.get("gradient_accumulation_steps", 1))
max_samples = train.data.get("max_samples") if hasattr(train, "data") else None
if a.batches > 0:
    batches = a.batches
elif max_samples is not None:
    batches = int(math.ceil(int(max_samples) / batch_size))
else:
    batches = 0
tok = AutoTokenizer.from_pretrained(str(train.model.model_path), local_files_only=True)
loader = build_split_loaders(task, data, batch_size, pin_memory=False, seed=seed + a.rank)[0]
dataset = loader.dataset
if hasattr(dataset, "set_epoch"):
    dataset.set_epoch(1)


def fp(batch):
    h = hashlib.sha256()
    fields = {}
    for key in sorted(batch):
        text = list(batch[key])
        feats = tok(text, padding=True, truncation=True, max_length=int(train.model.max_length), return_tensors="pt")
        h.update(key.encode())
        for name in ("input_ids", "attention_mask"):
            if name in feats:
                h.update(name.encode())
                h.update(feats[name].contiguous().cpu().numpy().tobytes())
        fields[key] = {"rows": int(feats["input_ids"].shape[0]), "padded_length": int(feats["input_ids"].shape[1])}
    return {"sha16": h.hexdigest()[:16], "fields": fields}


steps = {}
for i, batch in enumerate(loader):
    if batches and i >= batches:
        break
    step = i // accum + 1
    rec = fp(batch)
    rec["micro_batch"] = i
    rec["micro_in_step"] = i % accum
    steps.setdefault(str(step), []).append(rec)

step_hashes = {
    k: hashlib.sha256(json.dumps(steps[k], sort_keys=True).encode()).hexdigest()[:16]
    for k in sorted(steps, key=int)
}
all_steps_sha16 = hashlib.sha256(json.dumps(step_hashes, sort_keys=True).encode()).hexdigest()[:16]
out = {
    "config": a.config,
    "rank": a.rank,
    "world": a.world,
    "seed": seed,
    "loader_seed": seed + a.rank,
    "epoch": 1,
    "batch_size": batch_size,
    "accum": accum,
    "batches_requested": batches,
    "micro_batches_recorded": sum(len(v) for v in steps.values()),
    "step_hashes": step_hashes,
    "all_steps_sha16": all_steps_sha16,
    "steps": {k: steps[k] for k in sorted(steps, key=int)},
}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({"steps_recorded": len(steps), "micro_batches_recorded": out["micro_batches_recorded"],
                  "all_steps_sha16": all_steps_sha16}, indent=1))

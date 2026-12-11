#!/usr/bin/env python3
"""Tokenized input fingerprint for one rank of the original trainer entry.

Matches the trainer's loader: build_split_loaders(..., seed=seed+rank),
dataset.set_epoch(1), batch_size from the config.  Hashes the token ids and
attention masks of the first optimizer step (batches 0-3) and the first
measured step (batches 20-23 by default).
"""
import argparse
import hashlib
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--rank", type=int, default=0)
parser.add_argument("--world", type=int, default=1)
parser.add_argument("--out", required=True)
parser.add_argument("--batches", type=int, default=24)
parser.add_argument("--measured-start", type=int, default=20)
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
    if i >= a.batches:
        break
    if i < 4:
        step = 1
    elif a.measured_start <= i < a.measured_start + 4:
        step = 6
    else:
        continue
    rec = fp(batch)
    rec["micro_batch"] = i
    steps.setdefault(step, []).append(rec)

out = {
    "config": a.config,
    "rank": a.rank,
    "world": a.world,
    "seed": seed,
    "loader_seed": seed + a.rank,
    "epoch": 1,
    "batch_size": batch_size,
    "steps": {str(k): v for k, v in steps.items()},
}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))

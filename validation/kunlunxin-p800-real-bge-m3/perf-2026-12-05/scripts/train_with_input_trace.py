#!/usr/bin/env python3
"""Run the REAL trainer and record the batches actually pulled by train_epoch.

The trainer's `build_split_loaders` is wrapped, not re-implemented: every batch
that `train_epoch` pulls from the train loader is tokenized and written to
`$FLAGSCALE_INPUT_TRACE_DIR/rank{R}_input.jsonl` with the field texts hash,
token/mask hashes, lengths, row counts, optimizer-step/micro-batch index and a
timestamp.  This records the actual consumption order, including partial
windows before a failure/timeout.
"""
import argparse
import hashlib
import json
import os
import time

from omegaconf import OmegaConf
from transformers import AutoTokenizer

import flagscale.train.train_retrieval as tr


def sha_bytes(data):
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()[:16]


class RecordedLoader:
    def __init__(self, loader, tok, max_length, grad_accum, out_path, rank, world):
        self.loader = loader
        self.dataset = loader.dataset
        self.tok = tok
        self.max_length = max_length
        self.grad_accum = grad_accum
        self.out_path = out_path
        self.rank = rank
        self.world = world
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for i, batch in enumerate(self.loader):
            epoch = int(getattr(self.dataset, "_epoch", 0) or 0)
            rec = self.fingerprint(batch)
            rec.update({
                "time": time.time(),
                "rank": self.rank,
                "world": self.world,
                "epoch": epoch,
                "micro_batch": i,
                "optimizer_step": i // self.grad_accum + 1,
                "micro_in_step": i % self.grad_accum,
            })
            with open(self.out_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            yield batch

    def fingerprint(self, batch):
        h = hashlib.sha256()
        fields = {}
        tokens = 0
        for key in sorted(batch):
            texts = list(batch[key])
            h.update(key.encode())
            h.update(json.dumps(texts, ensure_ascii=False).encode())
            feats = self.tok(texts, padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt")
            ids = feats["input_ids"].cpu().numpy().tobytes()
            mask = feats["attention_mask"].cpu().numpy().tobytes()
            fields[key] = {
                "rows": int(feats["input_ids"].shape[0]),
                "padded_length": int(feats["input_ids"].shape[1]),
                "ids_sha16": sha_bytes(ids),
                "mask_sha16": sha_bytes(mask),
                "tokens": int(feats["attention_mask"].sum().item()),
            }
            tokens += fields[key]["tokens"]
        return {"texts_sha16": h.hexdigest()[:16], "fields": fields, "tokens": tokens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    cfg = OmegaConf.load(a.config_file)
    train_cfg = cfg.train
    out_dir = a.out_dir or os.environ.get("FLAGSCALE_INPUT_TRACE_DIR")
    if not out_dir:
        raise SystemExit("FLAGSCALE_INPUT_TRACE_DIR or --out-dir is required")
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    tok = AutoTokenizer.from_pretrained(str(train_cfg.model.model_path), local_files_only=True)
    max_length = int(train_cfg.model.get("max_length", 512))
    grad_accum = int(train_cfg.gradient_accumulation_steps)
    out_path = os.path.join(out_dir, f"rank{rank}_input.jsonl")

    original = tr.build_split_loaders

    def wrapped(task, data_cfg, batch_size, pin_memory, seed=None):
        loaders = original(task, data_cfg, batch_size, pin_memory, seed=seed)
        return (RecordedLoader(loaders[0], tok, max_length, grad_accum, out_path, rank, world),
                loaders[1], loaders[2])

    tr.build_split_loaders = wrapped
    print(f"[input-trace] rank={rank} world={world} out={out_path}", flush=True)
    tr.train(cfg)


if __name__ == "__main__":
    main()

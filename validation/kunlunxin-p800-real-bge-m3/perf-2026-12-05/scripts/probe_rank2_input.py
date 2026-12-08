#!/usr/bin/env python3
"""Run the rank2 first failing input through a single-card forward/backward.

Uses the same loader shard/seed/set_epoch(1) and max_samples=80 as the 3-card
probe, but runs the model on one physical card with CUDA_LAUNCH_BLOCKING=1 and
an explicit synchronize.  This separates card/input/operator failures from
FSDP2 collective ordering.
"""
import os
import time

os.environ["RANK"] = "2"
os.environ["WORLD_SIZE"] = "3"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
from omegaconf import OmegaConf
from flagscale.models.retrieval import build_retrieval_model
from flagscale.train.datasets.retrieval import build_split_loaders
from flagscale.train.losses.retrieval import loss_for_batch
from flagscale.train.train_retrieval import autocast_context

cfg = OmegaConf.load("/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
cfg.data.max_samples = 80
dev = torch.device("cuda")
model, processor = build_retrieval_model(str(cfg.model.model_type), cfg.model, torch.device("cpu"))
model.to(device=dev, dtype=torch.bfloat16)
model.train()
loader = build_split_loaders(str(cfg.task), cfg.data, int(cfg.batch_size),
                             pin_memory=False, seed=42 + 2)[0]
if hasattr(loader.dataset, "set_epoch"):
    loader.dataset.set_epoch(1)
batch = next(iter(loader))
torch.cuda.synchronize()
t0 = time.time()
with autocast_context(dev, "bf16"):
    loss = loss_for_batch(model, processor, str(cfg.task), batch, dev, float(cfg.temperature))
(loss / 4).backward()
torch.cuda.synchronize()
print(f"OK card={os.environ.get('CUDA_VISIBLE_DEVICES')} loss={float(loss.detach()):.6f} "
      f"wall_s={time.time() - t0:.3f}", flush=True)

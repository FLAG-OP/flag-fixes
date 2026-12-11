#!/usr/bin/env python3
"""Build the trainer's model/optimizer once and report the actual AdamW impl."""
import argparse
import json
import os

import torch
from omegaconf import OmegaConf

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg = OmegaConf.load(a.config).train
dev = torch.device("cuda")
from flagscale.models.retrieval import build_retrieval_model
from flagscale.train.train_retrieval import build_optimizer

model, _ = build_retrieval_model(str(cfg.model.model_type), cfg.model, torch.device("cpu"))
model.to(device=dev, dtype=torch.bfloat16)
params = [p for p in model.parameters() if p.requires_grad]
opt = build_optimizer(cfg.optimizer, params, allow_adafactor=False)
g = opt.param_groups[0]
rec = {
    "type": type(opt).__name__,
    "fused": bool(g.get("fused", False)),
    "foreach": str(g.get("foreach", "default")),
    "param_groups": len(opt.param_groups),
    "params": len(params),
    "env": {k: os.environ.get(k) for k in ("FLAGSCALE_ADAMW_FUSED", "GEMS_VENDOR")},
}
with open(a.out, "w") as f:
    json.dump(rec, f, indent=1)
print(json.dumps(rec, indent=1))

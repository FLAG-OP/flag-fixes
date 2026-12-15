"""Build the full-size BGE-M3 encoder from config and save ONE fixed random
initialization (issue #4 round-5 acceptance: 固定随机初始化的全尺寸模型).

Config = BAAI/bge-m3 (XLMRobertaModel): 24 layers, hidden 1024, 16 heads,
FFN 4096, vocab 250002, max_pos 8194. bf16 weights; the same state file feeds
native / FlagGems / candidate runs (same seed, same init).

Run: python3 build_model.py --out assets/model_init.pt
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from transformers import XLMRobertaConfig, XLMRobertaModel

SEED = 20261208

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="assets/model_init.pt")
ap.add_argument("--seed", type=int, default=SEED, help="override init seed (multi-seed task-impact runs)")
args = ap.parse_args()

cfg = XLMRobertaConfig(
    vocab_size=250002, hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
    intermediate_size=4096, hidden_act="gelu", max_position_embeddings=8194,
    type_vocab_size=1, pad_token_id=1, layer_norm_eps=1e-5, initializer_range=0.02,
    attention_probs_dropout_prob=0.0, hidden_dropout_prob=0.0,  # dropout off: fixed随机状态对照
)
torch.manual_seed(args.seed)
model = XLMRobertaModel(cfg)
n = sum(p.numel() for p in model.parameters())
state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
torch.save({"seed": args.seed, "config": cfg.to_dict(), "state": state}, args.out)

meta = {
    "seed": args.seed, "params": n,
    "config": {k: getattr(cfg, k) for k in ("vocab_size", "hidden_size", "num_hidden_layers",
                                            "num_attention_heads", "intermediate_size", "max_position_embeddings",
                                            "type_vocab_size", "pad_token_id", "hidden_act")},
    "dropout": "disabled (fixed随机状态对照)",
    "state_sha16": hashlib.sha256(open(args.out, "rb").read()).hexdigest()[:16],
    "file_bytes": Path(args.out).stat().st_size,
}
Path(args.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))

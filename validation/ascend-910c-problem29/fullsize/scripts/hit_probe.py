"""Per-config FlagGems hit evidence (round-7): import path, tree commit,
registered/fallback op counts, and the actual fwd/bwd kernel names for one
branch forward+backward (torch_npu msprof). Fast; runs per (tree, config)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
import npuprof

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="native", choices=["native", "gems_full", "gems_selective"])
ap.add_argument("--assets", default="assets")
ap.add_argument("--out", required=True)
args = ap.parse_args()

rec = {"config": args.config}
fg = None
if args.config != "native":
    import flag_gems as fg_mod
    fg = fg_mod
    if args.config == "gems_selective":
        fg.only_enable(include=["gelu", "gelu_backward", "gelu_and_mul"])
    else:
        fg.enable()
    rec["import_path"] = fg.__file__
    tree = str(Path(fg.__file__).resolve().parents[2])
    import subprocess as sp
    rec["tree_commit"] = (sp.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True).stdout or "").strip()
    import hashlib as _h
    diff = sp.run(["git", "-C", tree, "diff"], capture_output=True, text=True).stdout
    rec["tree_dirty"] = bool(diff.strip())
    rec["tree_diff_sha16"] = _h.sha256(diff.encode()).hexdigest()[:16] if diff.strip() else None
    ops = fg.all_registered_ops()
    rec["registered_ops_count"] = len(ops)
    rec["chunk_registered"] = [o for o in ops if "chunk" in o]
    rec["gelu_family_registered"] = sorted(o for o in ops if "gelu" in o.lower())

blob = torch.load(Path(args.assets) / "model_init.pt", map_location="cpu", weights_only=False)
from transformers import XLMRobertaConfig, XLMRobertaModel

cfg = XLMRobertaConfig(**{k: blob["config"][k] for k in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings", "type_vocab_size", "pad_token_id")})
cfg.attention_probs_dropout_prob = 0.0
cfg.hidden_dropout_prob = 0.0
model = XLMRobertaModel(cfg, add_pooling_layer=False)
model.load_state_dict({k: v for k, v in blob["state"].items() if not k.startswith("pooler.")}, strict=False)
model = model.to("npu", torch.bfloat16)
model.train()
inp = torch.load(Path(args.assets) / "inputs.pt", map_location="cpu", weights_only=False)
br = inp["micro_batches"][0]["branches"]["negative_3"]
ids, mask = br["ids"].to("npu"), br["mask"].to("npu")

def fwd_bwd():
    out = model(input_ids=ids, attention_mask=mask).last_hidden_state
    out.sum().backward()
    torch.npu.synchronize()

ks = npuprof.profile_kernels(fwd_bwd, iters=1, warmup=1)
rec["enqueue_names"] = ks["enqueue_names"][:24]
rec["gelu_kernels"] = sorted({n for n in ks["enqueue_names"] + ks["device_kernel_names"] if "gelu" in n.lower()})
rec["gelu_fwd_hit"] = [n for n in rec["gelu_kernels"] if "backward" not in n.lower()]
rec["gelu_bwd_hit"] = [n for n in rec["gelu_kernels"] if "backward" in n.lower() or "grad" in n.lower()]
rec["native_gelu_hit"] = [n for n in rec["gelu_kernels"] if "aclnn" in n.lower()]
rec["flaggems_hit"] = args.config != "native" and any("kernel" in n.lower() for n in rec["gelu_kernels"])
with open(args.out, "w") as f:
    json.dump(rec, f, indent=1)
print(json.dumps({k: rec.get(k) for k in ("config", "import_path", "tree_commit", "gelu_fwd_hit", "gelu_bwd_hit", "chunk_registered")}, indent=1)[:600])

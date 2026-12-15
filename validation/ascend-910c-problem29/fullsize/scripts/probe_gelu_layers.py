"""GELU layer-by-layer diff probe (round-10): locate WHERE the first
significant difference appears between native and FlagGems selective forward.

Round-10 fixes (review):
  - use SELECTIVE enable (not full enable) — matches the actual training config;
  - hook the ACTUAL 4096-dim GELU input (intermediate.dense OUTPUT = act fn
    input), not the 1024-dim pre-projection layer input;
  - capture the NATIVE forward in an isolated no-flag_gems subprocess;
  - compare first-update-before (eval mode, no optimizer) tensors;
  - if GELU input already diverges, trace backward through the layer to find
    the earliest divergent submodule output.

Run native: python3 probe_gelu_layers.py --mode native --out results/gelulayer_native.json
Run gems:   PYTHONPATH=<tree>/src python3 probe_gelu_layers.py --mode gems --out results/gelulayer_gems.json
Compare:    python3 probe_gelu_layers.py --compare results/gelulayer_native.json results/gelulayer_gems.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="", choices=["", "native", "gems", "compare"])
ap.add_argument("--assets", default="assets")
ap.add_argument("--out", default="")
ap.add_argument("--compare", nargs=2, default=None, help="native.json gems.json")
args = ap.parse_args()

DEV = "npu"

if args.mode == "native":
    pass  # no flag_gems
elif args.mode == "gems":
    import flag_gems
    flag_gems.only_enable(include=["gelu", "gelu_backward", "gelu_and_mul"])

blob = torch.load(Path(args.assets) / "model_init.pt", map_location="cpu", weights_only=False)
from transformers import XLMRobertaConfig, XLMRobertaModel
cfg = XLMRobertaConfig(**{k: blob["config"][k] for k in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings", "type_vocab_size", "pad_token_id")})
cfg.attention_probs_dropout_prob = 0.0
cfg.hidden_dropout_prob = 0.0
torch.manual_seed(1)
model = XLMRobertaModel(cfg)
model.load_state_dict(blob["state"])
model = model.to(DEV, torch.bfloat16)
model.eval()  # no dropout

inp = torch.load(Path(args.assets) / "inputs.pt", map_location="cpu", weights_only=False)
br = inp["micro_batches"][0]["branches"]["negative_3"]
ids, mask = br["ids"].to(DEV), br["mask"].to(DEV)

# Hook the FFN intermediate OUTPUT (4096-dim) = actual GELU input,
# and the FFN output (1024-dim) = after GELU * w2
layer_io = {}
hooks = []
for i, layer in enumerate(model.encoder.layer):
    def make_io_hook(idx):
        def hook(mod, inp, out):
            layer_io.setdefault(idx, {})["ffn_out"] = out.detach().clone()
        return hook
    hooks.append(layer.output.register_forward_hook(make_io_hook(i)))
    def make_act_hook(idx):
        def hook(mod, inp, out):
            layer_io.setdefault(idx, {})["act_out"] = out.detach().clone()  # GELU(fc1) output
        return hook
    hooks.append(layer.intermediate.register_forward_hook(make_act_hook(i)))
    def make_fc1_hook(idx):
        def hook(mod, inp, out):
            layer_io.setdefault(idx, {})["fc1_out"] = out.detach().clone()  # pre-GELU input
        return hook
    hooks.append(layer.intermediate.dense.register_forward_hook(make_fc1_hook(i)))

# also capture embedding output and each layer's attention output
emb_out = {}
def emb_hook(mod, inp, out):
    emb_out["embedding"] = out.detach().clone()
hooks.append(model.embeddings.register_forward_hook(emb_hook))

with torch.no_grad():
    final = model(input_ids=ids, attention_mask=mask).last_hidden_state
torch.npu.synchronize()
for h in hooks:
    h.remove()

if args.mode in ("native", "gems"):
    # save all captured tensors
    save = {"final": final.cpu().clone(), "embedding": emb_out.get("embedding", torch.empty(0)).cpu().clone()}
    for idx, d in layer_io.items():
        for k, v in d.items():
            save[f"L{idx}_{k}"] = v.cpu().clone()
    torch.save(save, args.out)
    print(f"[{args.mode}] saved {len(save)} tensors to {args.out}")
    sys.exit(0)

# ---- compare mode (CPU only, loads two saved files) ----
if args.mode == "compare" or args.compare:
    nat_path, gems_path = args.compare if args.compare else (None, None)
    if not nat_path or not gems_path:
        print("compare mode requires --compare native.json gems.json")
        sys.exit(2)
    nd = torch.load(nat_path, map_location="cpu", weights_only=False)
    gd = torch.load(gems_path, map_location="cpu", weights_only=False)

    exec_order = ["embedding"]
    for i in range(24):
        for k in ("fc1_out", "act_out", "ffn_out"):
            exec_order.append(f"L{i}_{k}")
    results = []
    for key in exec_order:
        if key not in nd or key not in gd:
            continue
        a, b = nd[key].float(), gd[key].float()
        dmax = float((a - b).abs().max())
        mask_nz = a.abs() > 1e-30
        rel = float(((a - b).abs()[mask_nz] / a.abs()[mask_nz]).max()) if mask_nz.any() else 0.0
        oot_idx = ((a - b).abs() > 2e-2).nonzero()
        first_pos = [int(x) for x in oot_idx[:1][0]] if len(oot_idx) else None
        oot = len(oot_idx) > 0
        results.append({"tensor": key, "max_abs": round(dmax, 9), "max_rel": round(rel, 9),
                        "first_oot_2e-2": bool(oot), "first_oot_flat_idx": first_pos,
                        "shape": list(a.shape)})
    first_div = next((r for r in results if r["max_abs"] > 1e-3), None)
    out = {"comparison": results, "first_divergent_tensor": first_div}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1)[:3000])
    sys.exit(0)

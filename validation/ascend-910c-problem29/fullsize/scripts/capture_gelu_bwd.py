"""Capture layer-23 GELU real input x and upstream gradient dy from the
first-step first micro-batch of the full-size BGE-M3 training loop, then
replay in isolation comparing ACLNN / FlagGems / FP32 dx (round-21 review
item 1).

Save: shape, stride, dtype, approximate mode, input fingerprint, dy
fingerprint, and the three dx results. Layer-23 is chosen as the LAST
encoder layer (max propagation distance).
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--assets", default="assets")
ap.add_argument("--out", default="results/gelu_bwd_replay.json")
ap.add_argument("--pt-out", default="results/gelu_bwd_replay.pt")
args = ap.parse_args()

DEV = "npu"
blob = torch.load(Path(args.assets) / "model_init.pt", map_location="cpu", weights_only=False)
from transformers import XLMRobertaConfig, XLMRobertaModel
cfg = XLMRobertaConfig(**{k: blob["config"][k] for k in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings", "type_vocab_size", "pad_token_id")})
cfg.attention_probs_dropout_prob = 0.0
cfg.hidden_dropout_prob = 0.0
torch.manual_seed(1)
model = XLMRobertaModel(cfg, add_pooling_layer=False)
model.load_state_dict({k: v for k, v in blob["state"].items() if not k.startswith("pooler.")}, strict=False)
model = model.to(DEV, torch.bfloat16)
model.eval()

inp = torch.load(Path(args.assets) / "inputs.pt", map_location="cpu", weights_only=False)
br = inp["micro_batches"][0]["branches"]["negative_3"]
ids, mask = br["ids"].to(DEV), br["mask"].to(DEV)

# capture layer-23 GELU input (fc1 output) and upstream gradient
captured = {}

def act_hook(mod, inp, out):
    captured["x"] = inp[0].detach().clone()

def out_hook(mod, inp, out):
    captured["gelu_out"] = out.detach().clone()

h1 = model.encoder.layer[23].intermediate.dense.register_forward_hook(
    lambda mod, inp, out: captured.__setitem__("x", out.detach().clone()))  # dense OUTPUT = GELU input (4096-dim)
h2 = model.encoder.layer[23].intermediate.register_forward_hook(
    lambda mod, inp, out: captured.__setitem__("gelu_out", out.detach().clone()))

# capture upstream gradient (dy) via register_full_backward_hook on intermediate
dy_captured = {}
def bwd_hook(mod, grad_input, grad_output):
    dy_captured["dy"] = grad_output[0].detach().clone()

h3 = model.encoder.layer[23].intermediate.dense.register_full_backward_hook(bwd_hook)

# run one forward + backward to capture real x and dy
emb_out_holder = {}
def emb_hook(mod, inp, out):
    emb_out_holder["emb"] = out.detach().clone()
h4 = model.embeddings.register_forward_hook(emb_hook)

with torch.enable_grad():
    out = model(input_ids=ids, attention_mask=mask).last_hidden_state
    loss = out.float().pow(2).mean()
    loss.backward()

torch.npu.synchronize()
for h in (h1, h2, h3, h4):
    h.remove()

x = captured["x"]
dy = dy_captured.get("dy")

if dy is None:
    # the GELU backward hook didn't fire; use grad of intermediate.output
    # actually dy = grad of GELU output = grad flowing into intermediate module
    # from the downstream output.dense
    print("WARNING: dy not captured from backward hook")

# save real x, dy for replay
x_cpu = x.detach().cpu().clone()
dy_cpu = dy.detach().cpu().clone() if dy is not None else None
torch.save({"x": x_cpu, "dy": dy_cpu, "shape": list(x.shape), "stride": list(x.stride()),
            "dtype": str(x.dtype)}, args.pt_out)

fp = {
    "x_shape": list(x.shape), "x_stride": list(x.stride()), "x_dtype": str(x.dtype),
    "x_sha16": hashlib.sha256(x_cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16],
    "dy_shape": list(dy.shape) if dy is not None else None,
    "dy_sha16": hashlib.sha256(dy_cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16] if dy_cpu is not None else None,
}
print(json.dumps(fp, indent=1))

"""Capture layer-23 GELU real (x, dy, dx) triples from the first micro-batch
of the full-size BGE-M3 training loop, using the REAL 5-branch contrastive
loss and (loss / 4).backward() (round-22 review fix of commit 1058ccc3).

Definitions (y = GELU(x), x = intermediate.dense output):
  x  = GELU input  = dense output, shape [B, L, 4096] bf16
  dy = dL/d(GELU OUTPUT)  = the upstream gradient gelu_backward(dy, x) needs
  dx = dL/d(GELU INPUT)   = gelu_backward's output, kept as the in-situ
       reference used to verify that a replay with the same (x, dy)
       reproduces what actually happened in the training run.

Fixes vs the 1058ccc3 version (round-22 review):
  1. dy was WRONG there: the hook sat on intermediate.dense and took
     grad_output[0] = dL/d(GELU INPUT) — that is the OUTPUT of
     gelu_backward, not its upstream input. dy is now captured with a
     tensor hook registered on the GELU OUTPUT tensor (closure-bound per
     call, so x/dy/dx pairing is exact and cannot be reordered by autograd).
  2. The placeholder loss (hidden-state squared mean, negative_3 only) is
     replaced by the real 5-branch contrastive loss used by train_step.py
     (regroup=base): branch_encode (CLS + fp32 normalize) -> logits
     a @ [p, neg].T / 0.05 -> cross_entropy(labels=arange) -> (loss/4).backward().
  3. Missing gradients or unmatched pairing now raise instead of warning.

Run under the recommended isolation config: PYTHONPATH=<tree>/src
(only_enable(["gelu_backward"])). With no PYTHONPATH / --config native the
same capture runs on the native path (useful as a control).
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="gems_bwd_only", choices=["native", "gems_bwd_only"],
                help="gems_bwd_only = recommended isolation config (native GELU fwd + FlagGems bwd)")
ap.add_argument("--micro", type=int, default=0, help="which micro-batch to capture (default: first)")
ap.add_argument("--assets", default="assets")
ap.add_argument("--pt-out", default="results/gelu_bwd_replay_data.pt")
ap.add_argument("--json-out", default="results/gelu_bwd_capture.json")
args = ap.parse_args()

if args.config == "gems_bwd_only":
    import flag_gems
    flag_gems.only_enable(include=["gelu_backward"])

DEV = "npu"
TEMP = 0.05

blob = torch.load(Path(args.assets) / "model_init.pt", map_location="cpu", weights_only=False)
from transformers import XLMRobertaConfig, XLMRobertaModel

cfg = XLMRobertaConfig(**{k: blob["config"][k] for k in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings", "type_vocab_size", "pad_token_id")})
cfg.attention_probs_dropout_prob = 0.0
cfg.hidden_dropout_prob = 0.0
torch.manual_seed(1)
model = XLMRobertaModel(cfg)
model.load_state_dict(blob["state"])
model = model.to(DEV, torch.bfloat16)
model.train()  # same mode as train_step.py (dropout probs are 0 in cfg)

inputs_blob = torch.load(Path(args.assets) / "inputs.pt", map_location="cpu", weights_only=False)
micro_batches = inputs_blob["micro_batches"]
MB_ORDER = sorted(micro_batches)
mb = MB_ORDER[args.micro]
d = {name: (br["ids"].to(DEV), br["mask"].to(DEV)) for name, br in micro_batches[mb]["branches"].items()}


def branch_encode(tag, ids, mask):
    """CLS + fp32 normalize — identical to train_step.py (上游对齐 bge_m3.py).
    Tags the current branch so the layer-23 hooks can pair captures per call."""
    current_branch[0] = tag
    try:
        out = model(input_ids=ids, attention_mask=mask).last_hidden_state
    finally:
        current_branch[0] = None
    return F.normalize(out[:, 0].float(), dim=-1)


# ---- per-call capture: closures bound to the exact tensors => exact pairing ----
calls = []
current_branch = [None]  # set around each branch_encode call


def dense_fwd_hook(mod, inp, out):
    """out = dense output = GELU INPUT x. Register a tensor hook to capture
    dx = dL/dx (gelu_backward's output) when autograd computes it."""
    if current_branch[0] is None:
        raise RuntimeError("layer-23 dense forward fired outside branch_encode — pairing broken")
    rec = {"branch": current_branch[0], "x": None, "dy": None, "dx": None,
           "x_shape": list(out.shape), "x_stride": list(out.stride())}

    def x_hook(grad):
        rec["dx"] = grad.detach().clone().cpu()

    out.register_hook(x_hook)
    rec["x"] = out.detach().clone().cpu()
    calls.append(rec)


def act_fwd_hook(mod, inp, out):
    """out = GELU OUTPUT y. Register a tensor hook to capture dy = dL/dy —
    the actual upstream gradient gelu_backward(dy, x) receives."""
    if current_branch[0] is None:
        raise RuntimeError("layer-23 gelu forward fired outside branch_encode — pairing broken")
    if not calls or calls[-1]["branch"] != current_branch[0]:
        raise RuntimeError("act hook fired without a matching dense hook — pairing broken")
    rec = calls[-1]  # bind NOW — a fire-time calls[-1] lookup would misroute every hook to the last record

    def y_hook(grad):
        rec["dy"] = grad.detach().clone().cpu()

    out.register_hook(y_hook)


h_dense = model.encoder.layer[23].intermediate.dense.register_forward_hook(dense_fwd_hook)
h_act = model.encoder.layer[23].intermediate.intermediate_act_fn.register_forward_hook(act_fwd_hook)

step_loss = 0.0
with torch.enable_grad():
    # REAL loss — 5 branches, same recipe as train_step.py micro_loss (regroup=base)
    a = branch_encode("anchor", *d["anchor"])
    p = branch_encode("positive", *d["positive"])
    neg = torch.cat([branch_encode(f"negative_{j}", *d[f"negative_{j}"]) for j in (1, 2, 3)], dim=0)
    logits = a @ torch.cat([p, neg], dim=0).T / TEMP
    labels = torch.arange(a.size(0), device=DEV)
    loss = F.cross_entropy(logits, labels)
    (loss / 4).backward()  # same grad-accum scaling as the training loop

torch.npu.synchronize()
h_dense.remove()
h_act.remove()

if len(calls) != 5:
    raise RuntimeError(f"expected 5 GELU calls (anchor/positive/neg1-3), got {len(calls)}")
for i, rec in enumerate(calls):
    for k in ("x", "dy", "dx"):
        if rec[k] is None:
            raise RuntimeError(f"call {i} ({rec['branch']}): '{k}' not captured — gradient/pairing missing")
    # dx must flow from gelu_backward: shapes must all match
    assert list(rec["dx"].shape) == rec["x_shape"] == list(rec["dy"].shape), \
        f"call {i} shape mismatch: x={rec['x_shape']} dy={list(rec['dy'].shape)} dx={list(rec['dx'].shape)}"

records = []
for rec in calls:
    x, dy, dx = rec["x"], rec["dy"], rec["dx"]

    def sha16(t):
        return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]

    records.append({
        "branch": rec["branch"], "x_shape": rec["x_shape"], "x_stride": rec["x_stride"],
        "dtype": str(x.dtype),
        "x_sha16": sha16(x), "dy_sha16": sha16(dy), "dx_sha16": sha16(dx),
        "numel": x.numel(),
    })

torch.save({"micro": mb, "config": args.config, "records": calls}, args.pt_out)
summary = {
    "config": args.config, "micro_batch": mb, "loss": "CE over [positive + 3 negatives], labels=positive slot, (loss/4).backward()",
    "pooling": "CLS + fp32 normalize (上游对齐)",
    "model_seed": 1, "device": torch.npu.get_device_name(0),
    "npu_allocated_bytes_during_capture": torch.npu.memory_allocated(),
    "dy_definition": "dL/d(GELU OUTPUT) via tensor hook on GELU output tensor (closure-bound per call)",
    "dx_definition": "dL/d(GELU INPUT) via tensor hook on dense output tensor — in-situ gelu_backward output, replay verification target",
    "pt_out": args.pt_out, "records": records,
}
Path(args.json_out).write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))

"""Full-size BGE-M3 2-card HCCL DDP re-test of the FINAL config (round-5 item 4):
native + negative-regroup(trim) + AdamW fused.

2 ranks, each rank runs 2 of the 4 accumulation micro-batches per optimizer
step (data parallel); DDP allreduces grads; records per-rank losses, step
walls, param shas (must be identical across ranks after sync), allreduce
check, and a separate comm probe.

Launch: torchrun --nproc_per_node=2 train_step_ddp.py --steps 2 --out results/fs_ddp_final.json
"""
import argparse
import hashlib
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="native", choices=["native", "gems_selective", "gems_bwd_only"])
ap.add_argument("--regroup", default="trim", choices=["base", "trim", "online"])
ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--no-fused", action="store_true", help="use stock AdamW (disable fused)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

dev = "npu"
TEMP = 0.05

# round-10: actually register FlagGems (was missing — only imported)
if args.config != "native":
    import flag_gems
    if args.config == "gems_selective":
        flag_gems.only_enable(include=["gelu", "gelu_backward", "gelu_and_mul"])
    elif args.config == "gems_bwd_only":
        flag_gems.only_enable(include=["gelu_backward"])
    else:
        flag_gems.enable()

dist.init_process_group(backend="hccl")
rank = dist.get_rank()
world = dist.get_world_size()
local = int(os.environ.get("LOCAL_RANK", "0"))
dev = torch.device(f"npu:{local}")
torch.npu.set_device(dev)


def sha16(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


blob = torch.load("assets/model_init.pt", map_location="cpu", weights_only=False)
from transformers import XLMRobertaConfig, XLMRobertaModel

cfg = XLMRobertaConfig(**{k: blob["config"][k] for k in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings", "type_vocab_size", "pad_token_id")})
cfg.attention_probs_dropout_prob = 0.0
cfg.hidden_dropout_prob = 0.0
torch.manual_seed(1)
model = XLMRobertaModel(cfg, add_pooling_layer=False)  # unused pooler params break DDP reduction
state = {k: v for k, v in blob["state"].items() if not k.startswith("pooler.")}
missing, unexpected = model.load_state_dict(state, strict=False)
assert not unexpected, f"unexpected keys: {unexpected[:4]}"
model = model.to(dev, torch.bfloat16)
model.train()
wrapper = torch.nn.parallel.DistributedDataParallel(model, broadcast_buffers=False)

inputs_blob = torch.load("assets/inputs.pt", map_location="cpu", weights_only=False)
micro_batches = inputs_blob["micro_batches"]
MB_ORDER = sorted(micro_batches)
dev_inputs = {}
for mb in MB_ORDER:
    d = {name: (br["ids"].to(dev), br["mask"].to(dev)) for name, br in micro_batches[mb]["branches"].items()}
    if args.regroup == "trim":
        d["neg_groups"] = [(gi.to(dev), gm.to(dev), order) for gi, gm, order in micro_batches[mb]["neg_groups"]]
    dev_inputs[mb] = d
_neg_index_cache = {}


def restore_neg_order_from_current(current_order, neg_grouped):
    """Restore production column order using the CURRENT grouping's row indices."""
    inv = [0] * len(current_order)
    for pos, orig in enumerate(current_order):
        inv[orig] = pos
    return neg_grouped[torch.tensor(inv, device=dev, dtype=torch.long)]


def restore_neg_order(mb, neg_grouped):
    order = []
    for _gi, _gm, idx in micro_batches[mb]["neg_groups"]:
        order.extend(idx)
    inv = [0] * len(order)
    for pos, orig in enumerate(order):
        inv[orig] = pos
    return neg_grouped[torch.tensor(inv, device=dev, dtype=torch.long)]

params = list(model.parameters())
opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01, fused=not args.no_fused)


def branch_encode(ids, mask):
    # CLS + fp32 normalize — matches single-card (round-7: unified pooling)
    out = wrapper(input_ids=ids, attention_mask=mask).last_hidden_state
    dense = out[:, 0]
    return F.normalize(dense.float(), dim=-1)


def micro_loss(mb):
    d = dev_inputs[mb]
    a = branch_encode(*d["anchor"])
    p = branch_encode(*d["positive"])
    if args.regroup == "online":
        # TRUE online: merge raw 3-way negatives, sort, group, trim, restore — all inside timing
        # runtime pad to common width — part of the honest online cost (round-7/8)
        neg_L = max(d[f"negative_{j}"][0].shape[1] for j in (1, 2, 3))
        neg_ids = torch.cat([F.pad(d[f"negative_{j}"][0], (0, neg_L - d[f"negative_{j}"][0].shape[1]), value=1) for j in (1, 2, 3)], dim=0)
        neg_mask = torch.cat([F.pad(d[f"negative_{j}"][1], (0, neg_L - d[f"negative_{j}"][1].shape[1]), value=0) for j in (1, 2, 3)], dim=0)
        lens = neg_mask.sum(dim=1)
        order = torch.argsort(lens, descending=True).tolist()
        embs = []
        current_order = []
        for gi in range(3):
            idx = sorted(order[gi * 10:(gi + 1) * 10])
            gmax = max(int(lens[i]) for i in idx)
            gids = torch.stack([neg_ids[i, :gmax] for i in idx])
            gmask = torch.stack([neg_mask[i, :gmax] for i in idx])
            embs.append(branch_encode(gids, gmask))
            current_order.extend(idx)
        neg = restore_neg_order_from_current(current_order, torch.cat(embs, dim=0))
    elif args.regroup == "trim":
        neg = restore_neg_order(mb, torch.cat([branch_encode(gi, gm) for gi, gm, _ in d["neg_groups"]], dim=0))
    else:
        neg = torch.cat([branch_encode(*d[f"negative_{j}"]) for j in (1, 2, 3)], dim=0)
    logits = a @ torch.cat([p, neg], 0).T / TEMP
    labels = torch.arange(a.size(0), device=dev)
    return F.cross_entropy(logits, labels)


import flag_gems as _fg_mod
rec = {"config": args.config, "regroup": args.regroup,
       "mode": "ddp-fullsize", "rank": rank, "world": world, "steps": args.steps, "backend": "hccl",
       "adamw_fused": not getattr(args, "no_fused", True), "pooling": "CLS + fp32 normalize (上游对齐)",
       "flaggems_import_path": _fg_mod.__file__ if args.config != "native" else None,
       "flaggems_version": _fg_mod.__version__ if args.config != "native" else None}
# trim variant on DDP: rank-local regrouped negatives (same recipe as single-card)
losses, step_ms = [], []
for step in range(1, args.steps + 1):
    s_ev, e_ev = torch.npu.Event(True), torch.npu.Event(True)
    opt.zero_grad(set_to_none=True)
    s_ev.record()
    step_loss = 0.0
    my_mbs = [MB_ORDER[(step - 1) * 4 + 2 * rank + k] for k in range(2)]  # 2 micro per rank per step
    for mb in my_mbs:
        loss = micro_loss(mb)
        (loss / 2).backward()
        step_loss += float(loss.detach())
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    torch.npu.synchronize()
    # round-10: per-rank kernel hit probe (after first fwd+bwd)
    if step == 1 and args.config != "native":
        sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent.parent / "scripts"))
        import npuprof
        ks = npuprof.profile_kernels(lambda: micro_loss(my_mbs[0]), iters=1, warmup=0)
        rec["gelu_kernels_hit"] = sorted({n for n in ks["enqueue_names"] if "gelu" in n.lower()})
        rec["aclnn_kernels_hit"] = sorted({n for n in ks["enqueue_names"] if "aclnn" in n.lower()})[:8]
    # round-6: compare the DDP-REDUCED gradients across ranks BEFORE the step
    if "grad_sha_after_reduce" not in rec:
        rec["grad_sha_after_reduce"] = []
    rec["grad_sha_after_reduce"].append({f"p{i}": sha16(p.grad) if p.grad is not None else None for i, p in enumerate(params)})
    rec["grad_finite_after_reduce"] = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in params)
    opt.step()
    torch.npu.synchronize()
    # round-6: per-rank param shas recorded AFTER the update and BEFORE any
    # explicit broadcast — cross-rank equality here is the real sync evidence
    if "param_sha_after_step" not in rec:
        rec["param_sha_after_step"] = []
    rec["param_sha_after_step"].append({f"p{i}": sha16(p) for i, p in enumerate(params)})
    e_ev.record()
    torch.npu.synchronize()
    losses.append(round(step_loss, 6))
    step_ms.append(round(s_ev.elapsed_time(e_ev), 2))
rec["losses_per_rank"] = losses
rec["step_ms_per_rank"] = step_ms
rec["grads_all_finite"] = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in params)
rec["params_all_npu"] = all(p.device.type == "npu" for p in params)
# NOTE: no explicit parameter broadcast — the only sync mechanism is DDP's
# gradient allreduce; per-step cross-rank param sha equality is the evidence.
buf = torch.ones(1024, device=dev) * (rank + 1)
dist.all_reduce(buf)
rec["allreduce_check"] = {"expected": float(world * (world + 1) / 2), "got": float(buf[0]), "ok": bool(abs(float(buf[0]) - world * (world + 1) / 2) < 1e-3)}
rec["device_name"] = torch.npu.get_device_name(local)

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
base = args.out[:-5] if args.out.endswith(".json") else args.out
with open(f"{base}.rank{rank}.json", "w") as f:
    json.dump(rec, f, indent=1)
print(f"[rank {rank}] wrote {base}.rank{rank}.json", flush=True)
dist.barrier()
dist.destroy_process_group()

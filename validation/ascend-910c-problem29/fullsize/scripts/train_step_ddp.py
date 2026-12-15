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
ap.add_argument("--config", default="native", choices=["native", "gems_selective", "gems_bwd_only", "gems_add_mul", "gems_mul"])
ap.add_argument("--regroup", default="trim", choices=["base", "trim", "online"])
ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--no-fused", action="store_true", help="use stock AdamW (disable fused)")
ap.add_argument("--profile-first-step", action="store_true",
                help="diagnostic: wrap the REAL step-1 forward+backward (grad-accum count, "
                     "update count and comm order untouched) in torch_npu.profiler and record "
                     "per-rank device kernel events (round-22 review: replaces the round-10 "
                     "forward-only enqueue probe)")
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
    elif args.config == "gems_add_mul":
        flag_gems.only_enable(include=["add", "mul"])
    elif args.config == "gems_mul":
        flag_gems.only_enable(include=["mul"])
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
# round-22: real fwd+bwd profiler for the diagnostic run (per-rank device events)
# torch_npu writes its parse dirs under cwd, so the whole profiled window runs
# inside a temp dir and cwd is restored afterwards (keeps the run tree clean)
first_step_prof = None
_prof_tmpdir = None
if args.profile_first_step:
    import tempfile
    import shutil

    import torch_npu.profiler as msprof
    first_step_prof = msprof.profile(activities=[msprof.ProfilerActivity.CPU, msprof.ProfilerActivity.NPU])
    _prof_tmpdir = tempfile.mkdtemp(prefix=f"npu_prof_rank{rank}_")
    # the profiled window runs with cwd=_prof_tmpdir (torch_npu writes parse
    # dirs under cwd) — resolve the output base to an ABSOLUTE path before
    # chdir so the exported per-rank kernel file survives the tmpdir cleanup
    _out_base_abs = os.path.abspath(args.out[:-5] if args.out.endswith(".json") else args.out)


def _export_first_step_profile(prof, base, rank, rec, tmpdir):
    """Parse the chrome trace of the profiled real step-1 fwd+bwd (written in
    `tmpdir`), aggregate device kernel events per rank, attach a compact
    summary to `rec`, and write the full per-rank kernel list next to `base`."""
    device_durs = {}
    enqueue_names = []
    trace_path = os.path.join(tmpdir, "trace.json")
    torch.npu.synchronize()
    prof.export_chrome_trace(trace_path)
    with open(trace_path) as f:
        t = json.load(f)
    events = t["traceEvents"] if isinstance(t, dict) else t
    # memory-management/metadata rows (Free, allocations, notifications) are not
    # compute kernels — exclude them from the device-kernel summary (round-26)
    _mem_mgmt = ("free", "malloc", "allocation", "release", "notify", "event_wait",
                 "computing", "communication", "memset", "memcpy", "sqe")
    for e in events:
        name = e.get("name", "")
        cat = e.get("cat")
        if cat == "enqueue":
            enqueue_names.append(name)
        elif cat is None and name and not name.startswith("torch_to_npu") and e.get("dur") is not None \
                and not any(k in name.lower() for k in _mem_mgmt):
            device_durs[name] = device_durs.get(name, 0.0) + e["dur"]
    kernels = sorted(device_durs.items(), key=lambda kv: -kv[1])
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    with open(f"{base}.prof.rank{rank}.json", "w") as f:
        json.dump({"rank": rank, "device_kernels": [{"name": k, "total_dur_us": round(v, 1)} for k, v in kernels],
                   "enqueue_names": enqueue_names}, f, indent=1)
    rec["step1_profile"] = {
        "n_device_kernel_names": len(kernels),
        "top_device_kernels": [{"name": k, "total_dur_us": round(v, 1)} for k, v in kernels[:12]],
        "gelu_enqueue_hits": sorted({n for n in enqueue_names if "gelu" in n.lower()}),
        "aclnn_enqueue_sample": sorted({n for n in enqueue_names if "aclnn" in n.lower()})[:8],
        "triton_enqueue_sample": sorted({n for n in enqueue_names if "kernel" in n.lower() or "triton" in n.lower()})[:8],
        "prof_file": f"{base}.prof.rank{rank}.json",
    }


for step in range(1, args.steps + 1):
    s_ev, e_ev = torch.npu.Event(True), torch.npu.Event(True)
    opt.zero_grad(set_to_none=True)
    use_prof = step == 1 and first_step_prof is not None
    if use_prof:
        _cwd0 = os.getcwd()
        os.chdir(_prof_tmpdir)
        first_step_prof.__enter__()
    s_ev.record()
    step_loss = 0.0
    my_mbs = [MB_ORDER[(step - 1) * 4 + 2 * rank + k] for k in range(2)]  # 2 micro per rank per step
    for mb in my_mbs:
        loss = micro_loss(mb)
        (loss / 2).backward()
        step_loss += float(loss.detach())
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    torch.npu.synchronize()
    if use_prof:
        first_step_prof.__exit__(None, None, None)
        _export_first_step_profile(first_step_prof, _out_base_abs, rank, rec, _prof_tmpdir)
        os.chdir(_cwd0)
        shutil.rmtree(_prof_tmpdir, ignore_errors=True)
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

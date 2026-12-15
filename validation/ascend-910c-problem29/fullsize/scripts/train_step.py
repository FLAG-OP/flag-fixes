"""Full-size BGE-M3 training step on Ascend 910C — ONE config per process.
Round-6 revision (review): upstream-aligned pooling/loss, honest numerics
capture, corrected throughput, online-regroup mode.

Model: XLMRobertaModel 24L/H1024/16H/FFN4096/vocab 250002 (567.8M params),
bf16, fixed random init (assets/model_init.pt — same file for every config).
Workload: batch 10, grad accum 4, 5 branches per micro-batch (anchor/positive/
negative_1..3, per-branch padded lengths + valid tokens from the archived
trace), 15 optimizer steps (1-5 warmup, 6-15 measured window), AdamW
lr 2e-5 / wd 0.01 / clip 1.0 (bge_m3.yaml).

Pooling/loss = 上游对齐 (flagscale/models/retrieval/bge_m3.py):
  dense = last_hidden_state[:, 0]                # CLS
  sentence_embedding = F.normalize(dense.float(), dim=-1)   # fp32 normalize
  scores = q_reps @ p_reps.T / temperature (0.05); CE with labels = positive slot

Timing: inputs are PRELOADED on device; each step's wall starts when the first
branch forward is enqueued and ends after optimizer step + synchronize. For
--regroup online, sorting/trimming/restore happen INSIDE the timed window
(pre-trimmed variants note their preprocessing is outside timing).

Numerics capture (all tensors CLONED before save — the round-5 archive stored
views whose torch.save carried 1.1 GB storages each):
  - per-step losses + grad L2 norms;
  - at --probe-step (default 6, first measured step) micro 0: anchor
    embedding, logits row 0, and SAMPLED GRADIENTS (embedding wgrad,
    layer0/layer23 weight-grad slices);
  - at the final step: sampled param tensors, AdamW exp_avg / exp_avg_sq
    slices, and the same slices of the INIT state — so Δθ vs the shared
    init, grads and moments are all comparable against the independent
    native run.

Configs: native | gems_full | gems_selective; --adamw-fused; --regroup
base|trim(pre-trimmed)|online; --dispatch-count; --profile-step.
"""
import argparse
import hashlib
import os
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, choices=["native", "gems_full", "gems_selective", "gems_bwd_only", "gems_bwd_ext", "gems_no_gelu_fwd", "gems_add_mul", "gems_mul", "gems_sum"])
ap.add_argument("--adamw-fused", action="store_true")
ap.add_argument("--regroup", default="base", choices=["base", "trim", "online"])
ap.add_argument("--update-precision", default="bf16", choices=["bf16", "fp32_master", "fp32_state"],
                help="round-24 paired diagnostic: bf16 = stock (baseline); fp32_master = fp32 "
                     "master-weight AdamW copied back to bf16 (AMP-style); fp32_state = manual "
                     "AdamW with fp32 m/v state, bf16 params. One factor changed at a time; "
                     "clip_grad_norm still operates on the bf16 model grads in all variants")
ap.add_argument("--model-init", default="", help="override model_init path (multi-seed runs)")
ap.add_argument("--dispatch-count", action="store_true")
ap.add_argument("--profile-step", type=int, default=0)
ap.add_argument("--probe-step", type=int, default=6)
ap.add_argument("--steps", type=int, default=15)
ap.add_argument("--assets", default="assets")
ap.add_argument("--out", required=True)
ap.add_argument("--no-probe", action="store_true", help="disable numerics probe (perf runs: no extra forward in the timing window)")
args = ap.parse_args()

DEV = "npu"
TEMP = 0.05
WARMUP = 5

if args.config != "native":
    import flag_gems
    if args.config == "gems_selective":
        flag_gems.only_enable(include=["gelu", "gelu_backward", "gelu_and_mul"])
    elif args.config == "gems_bwd_only":
        # native GELU forward + FlagGems backward (round-14: isolate GELU forward impact)
        flag_gems.only_enable(include=["gelu_backward"])
    elif args.config == "gems_bwd_ext":
        # extended backward: gelu_backward + layer_norm_backward + mm_backward + more
        flag_gems.only_enable(include=[
            "gelu_backward", "native_layer_norm_backward", "mm", "addmm",
            "bmm", "sum.dim_IntList", "mean.dim", "adaptive_avg_pool2d_backward",
        ])
    elif args.config == "gems_add_mul":
        # round-25: native GELU fwd/bwd + FlagGems pointwise add/mul only
        # (residual/bias adds path; single-rounding ops, expected bitwise-equal)
        flag_gems.only_enable(include=["add", "mul"])
    elif args.config == "gems_mul":
        # round-25: mul only — real hit with minimal call count (add measured
        # +19.2% vs native: 2311 calls x ~110us host enqueue is fatal)
        flag_gems.only_enable(include=["mul"])
    elif args.config == "gems_sum":
        # round-28: sum.dim_IntList only — include must match the IMPL function
        # name (sum_dim); the round-27 "sum" name never registered, so those
        # short A/B runs were native-vs-native (results kept, reclassified)
        flag_gems.only_enable(include=["sum_dim"])
    elif args.config == "gems_no_gelu_fwd":
        # round-15: enable ALL FlagGems EXCEPT gelu forward
        # (gelu_backward still registered; gelu forward stays native)
        flag_gems.enable(unused=["gelu"])
    else:
        flag_gems.enable()

def sha16(t):
    t = t.detach().clone()
    return hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


# ---- assets ----
_init_path = Path(args.model_init) if args.model_init else Path(args.assets) / "model_init.pt"
blob = torch.load(_init_path, map_location="cpu", weights_only=False)
from transformers import XLMRobertaConfig, XLMRobertaModel

cfg = XLMRobertaConfig(**{k: blob["config"][k] for k in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings", "type_vocab_size", "pad_token_id")})
cfg.attention_probs_dropout_prob = 0.0
cfg.hidden_dropout_prob = 0.0
torch.manual_seed(1)
model = XLMRobertaModel(cfg)
model.load_state_dict(blob["state"])
model = model.to(DEV, torch.bfloat16)
model.train()
named = dict(model.named_parameters())
_mem_baseline = torch.npu.memory_allocated()

inputs_blob = torch.load(Path(args.assets) / "inputs.pt", map_location="cpu", weights_only=False)
micro_batches = inputs_blob["micro_batches"]
MB_ORDER = sorted(micro_batches)
dev_inputs = {}
for mb in MB_ORDER:
    d = {name: (br["ids"].to(DEV), br["mask"].to(DEV)) for name, br in micro_batches[mb]["branches"].items()}
    if args.regroup in ("trim", "online"):
        d["neg_groups"] = [(gi.to(DEV), gm.to(DEV), order) for gi, gm, order in micro_batches[mb]["neg_groups"]]
    dev_inputs[mb] = d

params = list(model.parameters())
opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01, fused=args.adamw_fused)

# ---- round-24: update-precision variants (one factor at a time) ----
master = None
fp32_state = None
if args.update_precision == "fp32_master":
    master = [p.detach().clone().float() for p in params]
    opt_master = torch.optim.AdamW(master, lr=2e-5, weight_decay=0.01, fused=args.adamw_fused)
    master_by_param = {id(p): mp for p, mp in zip(params, master)}  # list.index breaks on tensor __eq__
elif args.update_precision == "fp32_state":
    fp32_state = {id(p): {"m": torch.zeros_like(p, dtype=torch.float32),
                          "v": torch.zeros_like(p, dtype=torch.float32)} for p in params}
_B1, _B2, _EPS = 0.9, 0.999, 1e-8  # torch AdamW defaults
_LR, _WD = 2e-5, 0.01


def optimizer_zero_grad():
    if args.update_precision == "fp32_master":
        for p in params:
            p.grad = None
    else:
        opt.zero_grad(set_to_none=True)


def optimizer_step():
    if args.update_precision == "bf16":
        opt.step()
    elif args.update_precision == "fp32_master":
        for mp, p in zip(master, params):
            mp.grad = p.grad.detach().float() if p.grad is not None else None
        opt_master.step()
        with torch.no_grad():
            for mp, p in zip(master, params):
                p.data.copy_(mp.data.to(torch.bfloat16))
    else:  # fp32_state: manual AdamW, fp32 m/v, bf16 params — matches stock formula
        _fp32_state_step[0] += 1
        t = _fp32_state_step[0]
        bc1 = 1 - _B1 ** t
        bc2 = 1 - _B2 ** t
        with torch.no_grad():
            for p in params:
                if p.grad is None:
                    continue
                st = fp32_state[id(p)]
                g = p.grad.detach().float()
                st["m"].mul_(_B1).add_(g, alpha=1 - _B1)
                st["v"].mul_(_B2).addcmul_(g, g, value=1 - _B2)
                p.data.mul_(1 - _LR * _WD)
                p.data.add_((st["m"] / bc1) / (st["v"] / bc2).sqrt().add_(_EPS), alpha=-_LR)


_fp32_state_step = [0]


def branch_encode(ids, mask):
    """上游对齐 pooling: CLS token -> fp32 normalize (bge_m3.py forward)."""
    out = model(input_ids=ids, attention_mask=mask).last_hidden_state
    dense = out[:, 0]
    return F.normalize(dense.float(), dim=-1)


_neg_index_cache = {}


def restore_neg_order(mb, neg_grouped, current_order=None):
    """Restore production column order. When current_order is given (online
    path), use the grouping produced INSIDE the timed window; otherwise use
    the offline neg_groups."""
    if current_order is not None:
        inv = [0] * len(current_order)
        for pos, orig in enumerate(current_order):
            inv[orig] = pos
        return neg_grouped[torch.tensor(inv, device=DEV, dtype=torch.long)]
    key = (mb,)
    if key not in _neg_index_cache:
        order = []
        for _gi, _gm, idx in micro_batches[mb].get("neg_groups", []):
            order.extend(idx)
        inv = [0] * len(order)
        for pos, orig in enumerate(order):
            inv[orig] = pos
        _neg_index_cache[key] = torch.tensor(inv, device=DEV, dtype=torch.long)
    return neg_grouped[_neg_index_cache[key]]


def micro_loss(mb):
    d = dev_inputs[mb]
    a = branch_encode(*d["anchor"])
    p = branch_encode(*d["positive"])
    if args.regroup in ("trim", "online"):
        neg = restore_neg_order(mb, torch.cat([branch_encode(gi, gm) for gi, gm, _ in d["neg_groups"]], dim=0))
    else:
        neg = torch.cat([branch_encode(*d[f"negative_{j}"]) for j in (1, 2, 3)], dim=0)
    logits = a @ torch.cat([p, neg], dim=0).T / TEMP
    labels = torch.arange(a.size(0), device=DEV)
    return F.cross_entropy(logits, labels), logits.detach(), a.detach()


def online_regroup_encode(mb):
    """--regroup online (round-7): everything from the RAW three negative
    branches happens INSIDE the timed window — merge 30 rows (runtime pad to
    common width), sort by valid length, split into groups of 10, trim each
    group to its own max, encode, restore the production column order."""
    d = dev_inputs[mb]
    a = branch_encode(*d["anchor"])
    p = branch_encode(*d["positive"])
    # runtime pad to a common width — part of the honest online cost (round-7)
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
    neg = restore_neg_order(mb, torch.cat(embs, dim=0), current_order=current_order)
    logits = a @ torch.cat([p, neg], dim=0).T / TEMP
    labels = torch.arange(a.size(0), device=DEV)
    return F.cross_entropy(logits, labels), logits.detach(), a.detach()


# ---- dispatch census ----
dispatch_census = None
if args.dispatch_count:
    from torch.utils._python_dispatch import TorchDispatchMode

    class Census(TorchDispatchMode):
        def __init__(self):
            self.counts = {}
            self.transposed_gelu_inputs = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            self.counts[name] = self.counts.get(name, 0) + 1
            if "gelu" in name.lower():
                t = args[0] if args else None
                if torch.is_tensor(t) and t.dim() >= 2 and not t.is_contiguous():
                    self.transposed_gelu_inputs.append({"op": name, "shape": list(t.shape), "stride": list(t.stride())})
            return func(*args, **(kwargs or {}))

    census = Census()
    with census:
        loss, _lg, _a = micro_loss(MB_ORDER[0])
        loss.backward()
        model.zero_grad(set_to_none=True)
    # round-26: census scope is ONE micro-batch (fwd+bwd of MB_ORDER[0]) — a full
    # optimizer step runs 4 micro-batches (grad accum x4); per-step counts are 4x
    dispatch_census = {"scope": "one micro-batch (fwd+bwd of MB_ORDER[0]); full optimizer step = x4 (grad accum)",
                       "counts": {k: v for k, v in sorted(census.counts.items(), key=lambda kv: -kv[1])[:60]},
                       "gelu_noncontig_inputs": census.transposed_gelu_inputs[:10],
                       "chunk_calls": sum(v for k, v in census.counts.items() if "chunk" in k),
                       "gelu_calls": sum(v for k, v in census.counts.items() if "gelu" in k.lower())}

# ---- msprof swimlane ----
prof_result = None
if args.profile_step:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
    import npuprof

    def classify(name):
        n = name.lower()
        if "gelu" in n: return "gelu"
        if "layernorm" in n or "layer_norm" in n or "rms" in n: return "norm"
        if "adam" in n or "foreach" in n or "lerp" in n or "apply" in n: return "optimizer"
        if "matmul" in n or name.startswith("mm") or "bmm" in n or "addmm" in n or "linear" in n: return "gemm"
        if "cast" in n or "copy" in n or "to_" in n: return "cast_copy"
        if "attn" in n or "flash" in n or "sdpa" in n or "bnd" in n: return "attention"
        if "softmax" in n: return "softmax"
        if "reduce" in n or "sum" in n or "mean" in n or "max" in n: return "reduction"
        return "other"

    def run_one_step():
        optimizer_zero_grad()
        for k in range(4):
            loss, _lg, _a = micro_loss(MB_ORDER[(args.profile_step - 1) * 4 + k])
            (loss / 4).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer_step()
        torch.npu.synchronize()

    ks = npuprof.profile_kernels(run_one_step, iters=1, warmup=1)
    classes = {}
    for name, us in ks["device_dur_us_sum"].items():
        classes.setdefault(classify(name), {})
        classes[classify(name)][name] = round(us, 1)
    prof_result = {"step": args.profile_step,
                   "class_total_us": dict(sorted({c: round(sum(v.values()), 1) for c, v in classes.items()}.items(), key=lambda kv: -kv[1])),
                   "kernels": classes}
    print("msprof class totals (us, profiler-inflated):", json.dumps(prof_result["class_total_us"]))

# ---- numerics capture helpers (CLONED small tensors) ----
GRAD_PROBE_NAMES = ["embeddings.word_embeddings.weight", "encoder.layer.0.attention.output.dense.weight", "encoder.layer.23.intermediate.dense.weight"]
PARAM_PROBE_NAMES = ["embeddings.word_embeddings.weight", "embeddings.position_embeddings.weight",
                     "encoder.layer.0.attention.output.dense.weight", "encoder.layer.23.intermediate.dense.weight"]


def capture_grads():
    g = {}
    for name in GRAD_PROBE_NAMES:
        t = named[name].grad
        g[name] = t.detach().float().cpu().flatten()[:4096].clone() if t is not None else None
    return g


def capture_params_moments():
    cap = {"params": {}, "exp_avg": {}, "exp_avg_sq": {}}
    for name in PARAM_PROBE_NAMES:
        cap["params"][name] = named[name].detach().float().cpu().flatten()[:4096].clone()
        if args.update_precision == "fp32_master":
            mp = master_by_param[id(named[name])]  # moments live on the fp32 master
            t = opt_master.state.get(mp, {})
        elif args.update_precision == "fp32_state":
            stt = fp32_state.get(id(named[name]), {})
            t = {"exp_avg": stt.get("m"), "exp_avg_sq": stt.get("v")}
        else:
            t = opt.state.get(named[name], {})
        for key in ("exp_avg", "exp_avg_sq"):
            m = t.get(key)
            cap[key][name] = m.detach().float().cpu().flatten()[:4096].clone() if m is not None else None
    return cap


def capture_probe(mb):
    # round-15: use the ACTUAL path being timed (match --config and --regroup)
    if args.regroup == "online":
        loss, logits, emb = online_regroup_encode(mb)
    elif args.regroup == "trim":
        loss, logits, emb = micro_loss(mb)
    else:
        loss, logits, emb = micro_loss(mb)
    torch.npu.synchronize()
    return {"loss": float(loss.detach()),
            "anchor_emb_f32": emb[:4].float().cpu().tolist(),
            "logits_row0_f32": logits.float().cpu()[0].tolist(),
            "capture_path": f"config={args.config} regroup={args.regroup}",
            "emb_sha": sha16(emb.float().cpu()),
            "logits_sha": sha16(logits.float().cpu())}


# ---- training loop ----
import subprocess as _sp
import hashlib as _hl
_fg_file = None
_fg_gelu_path = None
_fg_gelu_sha = None
_tree_commit = None
_tree_dirty = False
_tree_diff_sha = None
try:
    import flag_gems as _fg_mod
    _fg_file = _fg_mod.__file__
    # resolve the actual gelu.py that will be loaded
    _fg_pkg = Path(_fg_file).parent
    _gelu_oss = _fg_pkg / "ops" / "gelu.py"
    _gelu_backend = _fg_pkg / "runtime" / "backend" / "_ascend" / "ops" / "gelu.py"
    _gelu_file = _gelu_backend if _gelu_backend.exists() else _gelu_oss
    if _gelu_file.exists():
        _fg_gelu_path = str(_gelu_file)
        _fg_gelu_sha = _hl.sha256(_gelu_file.read_bytes()).hexdigest()[:16]
except Exception:
    pass
if _fg_file:
    _tree = str(Path(_fg_file).resolve().parents[2])
    _tree_commit = (_sp.run(["git", "-C", _tree, "rev-parse", "HEAD"], capture_output=True, text=True).stdout or "").strip() or None
    _diff = _sp.run(["git", "-C", _tree, "diff"], capture_output=True, text=True).stdout
    _tree_dirty = bool(_diff.strip())
    _tree_diff_sha = _hl.sha256(_diff.encode()).hexdigest()[:16] if _diff.strip() else None
    # round-10: verify import path matches expected tree; exit if wrong
    _expected_root = {"BASE_TREE": "/root/FlagGems", "CAND_TREE": "/root/FlagGems-candidate"}
    _expected = os.environ.get("EXPECTED_FLAGGEMS_TREE", "")
    if _expected and _expected in _expected_root.values():
        if _expected not in _tree:
            print(f"FATAL: expected tree {_expected} but loaded from {_tree}", file=sys.stderr)
            sys.exit(3)
rec = {"config": args.config, "adamw_fused": args.adamw_fused, "regroup": args.regroup,
       "update_precision": args.update_precision, "model_init": str(_init_path),
       "model_seed": blob.get("seed"),
       "flaggems_import_path": _fg_file, "flaggems_tree_commit": _tree_commit,
       "flaggems_tree_dirty": _tree_dirty, "flaggems_tree_diff_sha16": _tree_diff_sha,
       "gelu_file_path": _fg_gelu_path, "gelu_file_sha16": _fg_gelu_sha,
       "steps": args.steps, "warmup": WARMUP, "temperature": TEMP, "pooling": "CLS + fp32 normalize (上游对齐)",
       "loss": "CE over [positive + 3 negatives], labels=positive slot (上游对齐)",
       "lr": 2e-5, "weight_decay": 0.01, "clip": 1.0,
       "device": torch.npu.get_device_name(0),
       "note": "wall starts at first branch forward enqueue (device-side inputs ready); "
               "regroup trim preprocessing happens BEFORE timing; --regroup online does it INSIDE; "
               "steps 1-5 warmup, 6-15 measured"}

losses, grad_norms, step_walls, fwd_ms, bwd_ms, opt_ms = [], [], [], [], [], []
first_error = None
probe = None
grad_probe = None
t_total0 = time.perf_counter()
for step in range(1, args.steps + 1):
    s_ev, e_ev = torch.npu.Event(True), torch.npu.Event(True)
    fw = bw = om = 0.0
    optimizer_zero_grad()
    try:
        s_ev.record()
        step_loss = 0.0
        for k in range(4):
            mb = MB_ORDER[(step - 1) * 4 + k]
            f0, f1 = torch.npu.Event(True), torch.npu.Event(True)
            b0, b1 = torch.npu.Event(True), torch.npu.Event(True)
            f0.record()
            if args.regroup == "online":
                loss, logits, emb = online_regroup_encode(mb)  # 真·在线：合并/排序/分组/裁剪/还原全部在计时窗内 (round-7)
            elif args.regroup == "trim":
                loss, logits, emb = micro_loss(mb)  # 预裁剪：预处理在计时前
            else:
                loss, logits, emb = micro_loss(mb)
            torch.npu.synchronize()
            f1.record()
            scaled = loss / 4
            b0.record()
            scaled.backward()
            torch.npu.synchronize()
            b1.record()
            step_loss += float(loss.detach())
            fw += f0.elapsed_time(f1); bw += b0.elapsed_time(b1)
            if not args.no_probe and step == args.probe_step and k == 0 and probe is None:
                probe = capture_probe(mb)
                grad_probe = capture_grads()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        o0, o1 = torch.npu.Event(True), torch.npu.Event(True)
        o0.record()
        optimizer_step()
        torch.npu.synchronize()
        o1.record()
        e_ev.record()
        torch.npu.synchronize()
        om = o0.elapsed_time(o1)
        losses.append(round(step_loss, 6))
        grad_norms.append(float(gn))
        step_walls.append(round(s_ev.elapsed_time(e_ev), 2))
        fwd_ms.append(round(fw, 2)); bwd_ms.append(round(bw, 2)); opt_ms.append(round(om, 2))
    except Exception as ex:
        import traceback as _tb
        first_error = {"type": type(ex).__name__, "message": str(ex)[:400], "step": step,
                       "traceback_tail": _tb.format_exc()[-1500:]}
        torch.npu.synchronize()
        break
rec["total_wall_s"] = round(time.perf_counter() - t_total0, 1)

# ---- throughput from ACTUAL window totals (round-6 fix: 40 queries/step;
# positive tokens counted once) ----
measured_mbs = [MB_ORDER[(WARMUP + i) * 4 + k] for i in range(args.steps - WARMUP) for k in range(4)]
q_window = len(measured_mbs) * 10  # 4 micro x 10 queries = 40 per step
tok_window = 0
for mb in measured_mbs:
    for name, br in micro_batches[mb]["branches"].items():
        tok_window += br["tokens"]
if step_walls[WARMUP:]:
    wall_sum = sum(step_walls[WARMUP:])
    rec["throughput"] = {
        "window_queries": q_window, "window_tokens": tok_window, "window_ms": round(wall_sum, 1),
        "queries_per_s": round(q_window * 1000 / wall_sum, 2),
        "tokens_per_s": round(tok_window * 1000 / wall_sum, 0),
    }

measured = step_walls[WARMUP:]
if measured:
    rec["perf"] = {
        "steps_measured": len(measured),
        "step_p50_ms": statistics.median(measured),
        "step_p95_ms": sorted(measured)[int(round(0.95 * (len(measured) - 1)))],
        "step_mean_ms": round(statistics.mean(measured), 2),
        "fwd_p50_ms": statistics.median(fwd_ms[WARMUP:]), "bwd_p50_ms": statistics.median(bwd_ms[WARMUP:]),
        "opt_p50_ms": statistics.median(opt_ms[WARMUP:]),
        "peak_mem_gb": round(torch.npu.max_memory_allocated() / 1e9, 2),
    }
rec["memory_npu"] = {"baseline_after_model_MB": round(_mem_baseline / 1e6, 1),
                     "peak_MB": round(torch.npu.max_memory_allocated() / 1e6, 1),
                     "peak_reserved_MB": round(torch.npu.memory_reserved() / 1e6, 1)}
rec["losses"] = losses
rec["grad_norms"] = [round(g, 6) for g in grad_norms]
rec["step_walls_ms"] = step_walls
rec["first_error"] = first_error
rec["dispatch_census"] = dispatch_census
rec["msprof"] = prof_result

# ---- numerics artifacts (final step) + init slices for Δθ ----
final_cap = capture_params_moments()
init_named = {k: v.to(torch.bfloat16) for k, v in blob["state"].items()}
rec["numerics"] = {
    "probe_step": args.probe_step if not args.no_probe else None,
    "probe": probe,
    "grad_probe_step": args.probe_step,
    "sampling": {"param_slices": "flatten()[:4096] of " + "; ".join(PARAM_PROBE_NAMES),
                 "grad_slices": "same tensors, wgrad after the probe-step micro-0 backward",
                 "moments": "exp_avg / exp_avg_sq same slices, final step"},
    "final": {k: {n: ({"sha": sha16(v.to(torch.bfloat16)), "max_abs": float(v.abs().max()), "l2": float(v.norm())} if v is not None else None) for n, v in d.items()} for k, d in final_cap.items()},
}
torch.save({"final": final_cap, "grad_probe": grad_probe,
            "init": {n: init_named[n].float().cpu().flatten()[:4096].clone() for n in PARAM_PROBE_NAMES}},
           Path(args.out).with_suffix(".numerics.pt"))
if args.regroup == "trim":
    tb_ = sum(m["neg_pad_base"] for m in micro_batches.values())
    tt_ = sum(m["neg_pad_trim"] for m in micro_batches.values())
    tv_ = sum(m["neg_valid"] for m in micro_batches.values())
    rec["regroup_tokens"] = {"neg_valid": tv_, "neg_padded_base": tb_, "neg_padded_trim": tt_,
                             "padding_ratio_base": round(1 - tv_ / tb_, 4), "padding_ratio_trim": round(1 - tv_ / tt_, 4),
                             "timing_note": "trim preprocessing done BEFORE the timed window (--regroup online does it inside)"}

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    json.dump(rec, f, indent=1)
print(json.dumps({k: rec[k] for k in ("config", "adamw_fused", "regroup", "perf", "throughput", "first_error") if k in rec}, indent=1, default=str)[:1300])
if dispatch_census:
    print("chunk_calls:", dispatch_census["chunk_calls"], "| gelu_calls:", dispatch_census["gelu_calls"], "| gelu_noncontig:", dispatch_census["gelu_noncontig_inputs"])
sys.exit(0 if first_error is None else 1)

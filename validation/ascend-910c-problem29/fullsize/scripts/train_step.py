"""Full-size BGE-M3 training step on Ascend 910C — ONE config per process.

Model: XLMRobertaModel 24L/H1024/16H/FFN4096/vocab 250002 (567.8M params),
bf16, fixed random init (assets/model_init.pt, same file for every config).
Workload: batch 10, grad accum 4, 5 branches per micro-batch (anchor/positive/
negative_1..3, per-branch padded lengths + valid tokens from the archived
trace), triplet InfoNCE (temperature 0.05 per bge_m3.yaml), 15 optimizer steps
(1-5 warmup, 6-15 measured window), AdamW lr 2e-5 / wd 0.01 / clip 1.0.

Timing: inputs are PRELOADED on device; each step's wall starts when the first
branch forward is enqueued and ends after optimizer step + synchronize —
"从设备侧输入就绪开始测". No profiler in the main run.

Configs:
  --config native|gems_full|gems_selective
  --adamw-fused              single-item optimizer switch (same hyperparams)
  --chunk-native-fallback    F-4 candidate: torch.chunk routed to narrow-based
                             native views (only the broken path falls back;
                             other registrations untouched)
  --regroup base|trim        negative-length regroup input variant
  --dispatch-count           TorchDispatchMode op census for one step (F-4/F-5
                             full-size reachability evidence)
  --profile-step N           msprof chrome trace of optimizer step N (separate
                             process; NOT used for wall-time claims)
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, choices=["native", "gems_full", "gems_selective"])
ap.add_argument("--adamw-fused", action="store_true")
ap.add_argument("--chunk-native-fallback", action="store_true")
ap.add_argument("--regroup", default="base", choices=["base", "trim"])
ap.add_argument("--dispatch-count", action="store_true")
ap.add_argument("--profile-step", type=int, default=0, help="optimizer step to profile with msprof (0=off)")
ap.add_argument("--probe-step", type=int, default=6, help="optimizer step whose micro-0 embeddings/logits are captured for numerics comparison")
ap.add_argument("--steps", type=int, default=15)
ap.add_argument("--assets", default="assets")
ap.add_argument("--out", required=True)
args = ap.parse_args()

DEV = "npu"
TEMP = 0.05  # bge_m3.yaml temperature
WARMUP = 5

if args.chunk_native_fallback:
    # F-4 candidate (round-5, corrected): do NOT register the chunk family at
    # all — native aten::chunk is a pure view op with a native derivative.
    # (The first fallback attempt — narrow-based monkeypatch — still failed:
    # narrow is ALSO registered on PrivateUse1 without a derivative, archived
    # in probe_f4 logs.) All other FlagGems registrations are untouched.
    import flag_gems
    flag_gems.enable(unused=["chunk", "unsafe_chunk", "tensor_split", "split_with_sizes_copy"])
    _fallback_enabled = True

if args.config != "native" and not globals().get("_fallback_enabled"):
    import flag_gems
    if args.config == "gems_selective":
        flag_gems.only_enable(include=["gelu", "gelu_backward", "gelu_and_mul"])
    else:
        flag_gems.enable()



def sha16(t):
    t = t.detach()
    if hasattr(type(t), "full_tensor"):
        t = t.full_tensor()
    return hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


# ---- assets ----
model_file = Path(args.assets) / "model_init.pt"
blob = torch.load(model_file, map_location="cpu", weights_only=False)
from transformers import XLMRobertaConfig, XLMRobertaModel

cfg = XLMRobertaConfig(**{k: v for k, v in blob["config"].items() if k in XLMRobertaConfig.attribute_map.get("attention_probs_dropout_prob", XLMRobertaConfig().to_dict().keys()) or True})
cfg = XLMRobertaConfig(**{k: blob["config"][k] for k in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "max_position_embeddings", "type_vocab_size", "pad_token_id")})
cfg.attention_probs_dropout_prob = 0.0
cfg.hidden_dropout_prob = 0.0
torch.manual_seed(1)  # construction order must not matter: state is loaded next
model = XLMRobertaModel(cfg)
model.load_state_dict(blob["state"])
model = model.to(DEV, torch.bfloat16)
model.train()

inputs_blob = torch.load(Path(args.assets) / "inputs.pt", map_location="cpu", weights_only=False)
micro_batches = inputs_blob["micro_batches"]
MB_ORDER = sorted(micro_batches)
# inputs preloaded on device: 每 micro-batch 的 5 分支张量一次到位（设备侧输入就绪后才开始计时）
dev_inputs = {}
for mb in MB_ORDER:
    d = {}
    for name, br in micro_batches[mb]["branches"].items():
        d[name] = (br["ids"].to(DEV), br["mask"].to(DEV))
    if args.regroup == "trim":
        d["neg_groups"] = [(gi.to(DEV), gm.to(DEV), order) for gi, gm, order in micro_batches[mb]["neg_groups"]]
    dev_inputs[mb] = d

params = list(model.parameters())
opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01, fused=args.adamw_fused)


def branch_encode(ids, mask):
    out = model(input_ids=ids, attention_mask=mask).last_hidden_state
    m = mask.unsqueeze(-1).to(out.dtype)
    emb = (out * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
    return F.normalize(emb, dim=-1)


def micro_loss(mb, use_regroup):
    d = dev_inputs[mb]
    a = branch_encode(*d["anchor"])
    p = branch_encode(*d["positive"])
    if use_regroup:
        negs = []
        for gi, gm, _order in d["neg_groups"]:
            negs.append(branch_encode(gi, gm))
        neg = torch.cat(negs, dim=0)  # group rows concatenated; production slot mapping
        # NOTE: groups were sorted then rows kept in original relative order and
        # concatenated group-by-group; the score column order must match the
        # base variant to keep losses comparable — restore original order:
        neg = restore_neg_order(mb, neg)
    else:
        n1 = branch_encode(*d["negative_1"])
        n2 = branch_encode(*d["negative_2"])
        n3 = branch_encode(*d["negative_3"])
        neg = torch.cat([n1, n2, n3], dim=0)
    logits = a @ torch.cat([p, neg], dim=0).T / TEMP
    labels = torch.arange(a.size(0), device=DEV)
    return F.cross_entropy(logits, labels), logits.detach(), a.detach()


_neg_index_cache = {}


def restore_neg_order(mb, neg_grouped):
    """neg_groups rows are group-sorted; map back to the base column order."""
    key = (mb, args.regroup)
    if key not in _neg_index_cache:
        order = []
        for _gi, _gm, idx in micro_batches[mb]["neg_groups"]:
            order.extend(idx)
        # order[i] = original row index of grouped row i; invert
        inv = [0] * len(order)
        for pos, orig in enumerate(order):
            inv[orig] = pos
        _neg_index_cache[key] = torch.tensor(inv, device=DEV, dtype=torch.long)
    return neg_grouped[_neg_index_cache[key]]


# ---- dispatch census (F-4/F-5 full-size reachability) ----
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
        loss, _lg, _a = micro_loss(MB_ORDER[0], args.regroup == "trim")
        loss.backward()
        model.zero_grad(set_to_none=True)
    dispatch_census = {"counts": {k: v for k, v in sorted(census.counts.items(), key=lambda kv: -kv[1])[:60]},
                       "gelu_noncontig_inputs": census.transposed_gelu_inputs[:10],
                       "chunk_calls": sum(v for k, v in census.counts.items() if "chunk" in k),
                       "gelu_calls": sum(v for k, v in census.counts.items() if "gelu" in k.lower())}

# ---- msprof swimlane for one optimizer step (separate process/flag; profiler
# inflates timings — never used for wall-time claims) ----
prof_result = None
if args.profile_step:
    import os as _os
    _sys_path = str(Path(__file__).resolve().parent.parent.parent / "scripts")
    sys.path.insert(0, _sys_path)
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
        if "cat" == n or "narrow" in n or "view" in n or "reshape" in n: return "layout"
        return "other"

    def run_one_step():
        mb0 = MB_ORDER[(args.profile_step - 1) * 4]
        opt.zero_grad(set_to_none=True)
        for k in range(4):
            mb = MB_ORDER[(args.profile_step - 1) * 4 + k]
            loss, _lg, _a = micro_loss(mb, args.regroup == "trim")
            (loss / 4).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.npu.synchronize()

    ks = npuprof.profile_kernels(run_one_step, iters=1, warmup=1)
    classes = {}
    for name, us in ks["device_dur_us_sum"].items():
        classes.setdefault(classify(name), {})
        classes[classify(name)][name] = round(us, 1)
    class_tot = {c: round(sum(v.values()), 1) for c, v in classes.items()}
    prof_result = {"step": args.profile_step, "class_total_us": dict(sorted(class_tot.items(), key=lambda kv: -kv[1])),
                   "kernels": classes}
    print("msprof class totals (us, profiler-inflated):", json.dumps(prof_result["class_total_us"]))

# ---- training loop ----
rec = {"config": args.config, "adamw_fused": args.adamw_fused, "chunk_native_fallback": args.chunk_native_fallback,
       "regroup": args.regroup, "steps": args.steps, "warmup": WARMUP, "temperature": TEMP,
       "model_file": str(model_file), "params": sum(p.numel() for p in params),
       "lr": 2e-5, "weight_decay": 0.01, "clip": 1.0, "device": torch.npu.get_device_name(0),
       "note": "wall starts at first branch forward enqueue (device-side inputs ready); steps 1-5 warmup, 6-15 measured"}

losses, grad_norms, step_walls, fwd_ms, bwd_ms, opt_ms = [], [], [], [], [], []
first_error = None
probe = None
param_probe_names = ["embeddings.word_embeddings.weight", "embeddings.position_embeddings.weight",
                     "encoder.layer.0.attention.output.dense.weight", "encoder.layer.23.intermediate.dense.weight"]
t_total0 = time.perf_counter()
for step in range(1, args.steps + 1):
    s_ev, e_ev = torch.npu.Event(True), torch.npu.Event(True)
    fw = bw = om = 0.0
    opt.zero_grad(set_to_none=True)
    try:
        s_ev.record()
        step_loss = 0.0
        for k in range(4):
            mb = MB_ORDER[(step - 1) * 4 + k]
            f0 = torch.npu.Event(True); f1 = torch.npu.Event(True)
            b0 = torch.npu.Event(True); b1 = torch.npu.Event(True)
            f0.record()
            loss, logits, anchor_emb = micro_loss(mb, args.regroup == "trim")
            torch.npu.synchronize()
            f1.record()
            scaled = loss / 4
            b0.record()
            scaled.backward()
            torch.npu.synchronize()
            b1.record()
            step_loss += float(loss.detach())
            if step == args.probe_step and k == 0 and probe is None:
                probe = {"anchor_emb_f32": anchor_emb.float().cpu().tolist()[:4],
                         "logits_row0_f32": logits.float().cpu()[0].tolist()[:8],
                         "logits_sha": sha16(logits.float().cpu()),
                         "emb_sha": sha16(anchor_emb.float().cpu())}
            fw += f0.elapsed_time(f1); bw += b0.elapsed_time(b1)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        o0 = torch.npu.Event(True); o1 = torch.npu.Event(True)
        o0.record()
        opt.step()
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

measured = step_walls[WARMUP:]
measured_f = fwd_ms[WARMUP:]; measured_b = bwd_ms[WARMUP:]; measured_o = opt_ms[WARMUP:]
if measured:
    rec["perf"] = {
        "steps_measured": len(measured),
        "step_p50_ms": statistics.median(measured),
        "step_p95_ms": sorted(measured)[int(round(0.95 * (len(measured) - 1)))],
        "step_mean_ms": round(statistics.mean(measured), 2),
        "fwd_p50_ms": statistics.median(measured_f), "bwd_p50_ms": statistics.median(measured_b),
        "opt_p50_ms": statistics.median(measured_o),
        "queries_per_s": round(10 * 1000 / statistics.median(measured), 1),
        "tokens_per_s": round(sum(micro_batches[MB_ORDER[(WARMUP + i) * 4 + k]]["branches"]["anchor"]["tokens"] + sum(
            micro_batches[MB_ORDER[(WARMUP + i) * 4 + k]]["branches"][f"negative_{j}"]["tokens"] +
            micro_batches[MB_ORDER[(WARMUP + i) * 4 + k]]["branches"]["positive"]["tokens"]
            for j in (1, 2, 3)) for i in range(len(measured)) for k in range(4)) / (len(measured) * statistics.median(measured)) * 1000, 0),
        "peak_mem_gb": round(torch.npu.max_memory_allocated() / 1e9, 2),
    }
rec["losses"] = losses
rec["grad_norms"] = [round(g, 6) for g in grad_norms]
rec["step_walls_ms"] = step_walls
rec["fwd_ms_per_step"] = fwd_ms
rec["bwd_ms_per_step"] = bwd_ms
rec["opt_ms_per_step"] = opt_ms
rec[f"probe_step{args.probe_step}_micro0"] = probe
rec["probe_step"] = args.probe_step
rec["first_error"] = first_error
rec["msprof"] = prof_result
rec["dispatch_census"] = dispatch_census
# final param probes (numerics comparison vs native)
probe_tensors = {}
for name in param_probe_names:
    t = dict(model.named_parameters())[name]
    probe_tensors[name] = t.detach().float().cpu().flatten()[:4096]
rec["param_probe"] = {k: {"sha": sha16(v.to(torch.bfloat16)), "max_abs": float(v.abs().max()), "l2": float(v.norm())} for k, v in probe_tensors.items()}
torch.save(probe_tensors, Path(args.out).with_suffix(".params.pt"))
if args.regroup == "trim":
    tb = sum(m["neg_pad_base"] for m in micro_batches.values())
    tt = sum(m["neg_pad_trim"] for m in micro_batches.values())
    tv = sum(m["neg_valid"] for m in micro_batches.values())
    rec["regroup_tokens"] = {"neg_valid": tv, "neg_padded_base": tb, "neg_padded_trim": tt,
                             "padding_ratio_base": round(1 - tv / tb, 4), "padding_ratio_trim": round(1 - tv / tt, 4)}

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    json.dump(rec, f, indent=1)
print(json.dumps({k: rec[k] for k in ("config", "adamw_fused", "chunk_native_fallback", "regroup", "perf", "first_error") if k in rec}, indent=1, default=str)[:1200])
if dispatch_census:
    print("chunk_calls:", dispatch_census["chunk_calls"], "| gelu_calls:", dispatch_census["gelu_calls"], "| gelu_noncontig:", dispatch_census["gelu_noncontig_inputs"])
sys.exit(0 if first_error is None else 1)

"""Ascend 910C probe 8: multi-card (2-chip HCCL) distributed whole-step test.

Issue #4: "有真实多卡环境时补通信/分布式整步测试；没有则登记 pending" — this
platform HAS 8 boards / 16 chips, so a 2-rank HCCL whole-step test runs here.

Design:
  - torchrun --nproc_per_node=2, backend hccl (torch_npu);
  - fixed-seed gated MLP + 2-layer attention Net (same block family as
    small_model.py), DDP-wrapped: forward + loss + backward (HCCL allreduce)
    + AdamW step per iteration — the "distributed whole step";
  - configs: native | gems_full | gems_selective (per-process isolation);
  - records: per-rank per-step losses, grad/param shas, step wall times
    (npu events), an explicit HCCL allreduce check, sanity asserts;
  - FSDP2 probe (--mode fsdp2): torch 2.10 fully_shard on 2 npu ranks;
    any failure is recorded as blocked/pending evidence, never as pass.

Launch:
  torchrun --nproc_per_node=2 probe8_multicard.py --config native --out results/probe8_ddp_native.json
"""
import argparse
import hashlib
import json
import os

import torch
import torch.nn.functional as F
import torch.distributed as dist

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, choices=["native", "gems_full", "gems_selective"])
ap.add_argument("--mode", default="ddp", choices=["ddp", "fsdp2"])
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--out", required=True)
ap.add_argument("--chunk-native-fallback", action="store_true")
args = ap.parse_args()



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


class Block(torch.nn.Module):
    def __init__(self, d, h, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w1 = torch.nn.Parameter(torch.randn(d, h, generator=g) * 0.02)
        self.w3 = torch.nn.Parameter(torch.randn(d, h, generator=g) * 0.02)
        self.w2 = torch.nn.Parameter(torch.randn(h, d, generator=g) * 0.02)
        self.ln_g = torch.nn.Parameter(torch.ones(d))
        self.ln_b = torch.nn.Parameter(torch.zeros(d))
        self.qkv = torch.nn.Parameter(torch.randn(d, 3 * d, generator=g) * 0.02)
        self.wo = torch.nn.Parameter(torch.randn(d, d, generator=g) * 0.02)

    def forward(self, x):
        u = x * self.ln_g + self.ln_b
        q, k, v = (u @ self.qkv).chunk(3, dim=-1)
        att = torch.softmax(q @ k.transpose(-2, -1) / (q.size(-1) ** 0.5), dim=-1) @ v
        x = x + att @ self.wo
        h = u @ self.w1
        x = x + (F.gelu(h, approximate="none") * (u @ self.w3)) @ self.w2
        return x


class Net(torch.nn.Module):
    def __init__(self, d, h, L):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(d, h, 100 + i) for i in range(L)])
        self.emb = torch.nn.Embedding(64, d)
        self.head = torch.nn.Parameter(torch.randn(d, d) * 0.02)

    def forward(self, tok):
        x = self.emb(tok)
        for blk in self.blocks:
            x = blk(x)
        return (x @ self.head).float()


dist.init_process_group(backend="hccl")
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
rank = dist.get_rank()
world = dist.get_world_size()
dev = torch.device(f"npu:{local_rank}")
torch.npu.set_device(dev)


def sha(t):
    # FSDP2 params/grads are DTensor subclasses (.numpy() unsupported) — gather first
    if hasattr(type(t), "full_tensor"):
        try:
            t = t.full_tensor()
        except Exception:
            t = t.to_local()
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


torch.manual_seed(1234)  # identical params on every rank (DDP broadcasts anyway)
B, S, D, H, L = 4, 128, 256, 512, 2
net = Net(D, H, L)

if args.mode == "ddp":
    net = net.to(dev)
    wrapper = torch.nn.parallel.DistributedDataParallel(net, broadcast_buffers=False)
    inner = net
else:
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    for blk in net.blocks:
        fully_shard(blk, mp_policy=mp)
    fully_shard(net.emb, mp_policy=mp)
    fully_shard(net, mp_policy=mp)
    net.to(dev)
    wrapper = net
    inner = net

params = list(inner.parameters())
rec = {"config": args.config, "mode": args.mode, "rank": rank, "world_size": world, "chunk_native_fallback": args.chunk_native_fallback,
       "device": str(dev), "device_name": torch.npu.get_device_name(local_rank),
       "backend": "hccl", "params_all_npu": all(p.device.type == "npu" for p in params),
       "note": "every rank writes its own file <out>.rank<i>.json; the post-run verifier aggregates all ranks (review round 1, item 1: one rank cannot stand for the whole job)"}
opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)

g = torch.Generator().manual_seed(42 + rank)  # per-rank data, DDP syncs grads
tok = torch.randint(0, 64, (B, S), generator=g).to(dev)

losses, step_ms = [], []
for st in range(args.steps):
    s = torch.npu.Event(True)
    e = torch.npu.Event(True)
    s.record()
    loss = wrapper(tok).pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    torch.npu.synchronize()
    e.record()
    torch.npu.synchronize()
    losses.append(round(float(loss.detach()), 6))
    step_ms.append(round(s.elapsed_time(e), 2))

rec["losses_per_rank"] = losses
rec["step_ms_per_rank"] = step_ms
rec["grads_all_finite"] = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in params)
rec["grad_sha"] = {f"param_{i}": sha(p.grad) if p.grad is not None else None for i, p in enumerate(params)}
rec["param_sha"] = {f"param_{i}": sha(p) for i, p in enumerate(params)}
rec["grad_norm_l2"] = float(torch.sqrt(sum((p.grad**2).sum() for p in params if p.grad is not None)))

# explicit HCCL allreduce to prove collective works end-of-run
buf = torch.ones(1024, device=dev) * (rank + 1)
dist.all_reduce(buf)
rec["allreduce_check"] = {"sum_expected": float(world * (world + 1) / 2), "got": float(buf[0]), "ok": bool(abs(float(buf[0]) - world * (world + 1) / 2) < 1e-3)}

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
base = args.out[:-5] if args.out.endswith(".json") else args.out
out_path = f"{base}.rank{rank}.json"
with open(out_path, "w") as f:
    json.dump(rec, f, indent=1)
print(f"[rank {rank}] wrote {out_path} " + json.dumps({k: rec[k] for k in ("config", "mode", "step_ms_per_rank")})[:240], flush=True)

dist.barrier()
dist.destroy_process_group()

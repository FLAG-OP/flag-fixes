"""Ascend 910C problem29 small-model training comparison v1.

Same structure/methodology as ZW810E issue #5 v2.1, adapted to NPU:
  - device = torch.device("npu"); model/head/embedding/tokens moved to device,
    ALL BEFORE optimizer construction; asserts recorded;
  - explicit attention (matmul+softmax) — same as ZW810E: keeps the model on
    well-supported ops so the gelu-path comparison is the subject; sdpa in
    training shapes is separately probed (probe7);
  - unified 8 steps; per-step losses, final per-param grad sha256 + max_abs +
    device, final param sha256;
  - per-step npu-Event wall times; optimizer step timed separately;
  - profiler hit evidence via torch_npu profiler (npuprof.py): gelu triton
    names under gems configs / aclnnGelu under native.

Run per config in an isolated process with the tree under test on PYTHONPATH:
  native | gems_full | gems_selective (+ candidate tree runs, label recorded).
"""
import argparse
import hashlib
import json

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True, choices=["native", "gems_full", "gems_selective"])
ap.add_argument("--tree-label", default="baseline")
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--optim", default="stock", choices=["stock", "fused"])
ap.add_argument("--out", required=True)
ap.add_argument("--chunk-native-fallback", action="store_true")
args = ap.parse_args()

DEVICE = torch.device("npu")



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
        self.w3 = torch.nn.Parameter(torch.randn(d, h, generator=g) * 0.02)  # gated MLP
        self.w2 = torch.nn.Parameter(torch.randn(h, d, generator=g) * 0.02)
        self.ln_g = torch.nn.Parameter(torch.ones(d))
        self.ln_b = torch.nn.Parameter(torch.zeros(d))
        self.qkv = torch.nn.Parameter(torch.randn(d, 3 * d, generator=g) * 0.02)
        self.wo = torch.nn.Parameter(torch.randn(d, d, generator=g) * 0.02)

    def forward(self, x):
        u = x * self.ln_g + self.ln_b
        q, k, v = (u @ self.qkv).chunk(3, dim=-1)
        # explicit attention (matmul+softmax), same as ZW810E: subject is the
        # gelu path; sdpa training shapes probed separately in probe7
        att = torch.softmax(q @ k.transpose(-2, -1) / (q.size(-1) ** 0.5), dim=-1) @ v
        x = x + att @ self.wo
        h = u @ self.w1
        x = x + (F.gelu(h, approximate="none") * (u @ self.w3)) @ self.w2
        return x


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def main():
    torch.manual_seed(0)
    B, S, D, H, L = 8, 128, 256, 512, 2
    blocks = torch.nn.ModuleList([Block(D, H, 100 + i) for i in range(L)]).to(DEVICE)
    head = (torch.randn(D, D) * 0.02).to(DEVICE)
    head = torch.nn.Parameter(head)
    params = list(blocks.parameters()) + [head]
    rec = {"config": args.config, "tree_label": args.tree_label, "optim": args.optim, "chunk_native_fallback": args.chunk_native_fallback,
           "device": str(DEVICE), "device_name": torch.npu.get_device_name(0)}

    # embedding created BEFORE optimizer and included in params
    g = torch.Generator().manual_seed(42)
    tok = torch.randint(0, 64, (B, S), generator=g).to(DEVICE)
    emb = torch.nn.Embedding(64, D).to(DEVICE)
    with torch.no_grad():
        emb.weight.copy_((torch.randn(64, D, generator=g) * 0.02).to(DEVICE))
    params = params + list(emb.parameters())

    # device assertions BEFORE optimizer construction
    rec["params_all_npu_before_optim"] = all(p.device.type == "npu" for p in params)

    kw = dict(lr=1e-3, weight_decay=0.01)
    if args.optim == "fused":
        kw["fused"] = True
    opt = torch.optim.AdamW(params, **kw)
    rec["optimizer_choice"] = args.optim

    rec["tokens_npu"] = tok.device.type == "npu"
    rec["embedding_trainable_in_params"] = any(p is emb.weight for p in params)
    rec["steps"] = args.steps
    losses, step_ms, opt_ms = [], [], []
    for st in range(args.steps):
        s = torch.npu.Event(True)
        e = torch.npu.Event(True)
        so = torch.npu.Event(True)
        eo = torch.npu.Event(True)
        s.record()
        x = emb(tok)
        for blk in blocks:
            x = blk(x)
        logits = x @ head
        loss = logits.float().pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        so.record()
        opt.step()
        eo.record()
        torch.npu.synchronize()
        e.record()
        torch.npu.synchronize()
        losses.append(float(loss.detach()))
        step_ms.append(round(s.elapsed_time(e), 2))
        opt_ms.append(round(so.elapsed_time(eo), 3))

    rec["losses"] = losses
    rec["step_ms"] = step_ms
    rec["optimizer_ms"] = opt_ms

    # device + evidence asserts AFTER training
    rec["grads_all_on_npu"] = all(p.grad is not None and p.grad.device.type == "npu" for p in params)
    rec["all_grads_present"] = all(p.grad is not None for p in params)
    rec["grad_stats"] = {}
    for i, p in enumerate(params):
        n = f"param_{i}" + ("_embedding_weight" if p is emb.weight else "")
        rec["grad_stats"][n] = {
            "device": p.grad.device.type if p.grad is not None else None,
            "grad_sha": sha(p.grad) if p.grad is not None else None,
            "grad_max_abs": float(p.grad.abs().max()) if p.grad is not None and p.grad.numel() else 0.0,
            "grad_finite": bool(torch.isfinite(p.grad).all().item()) if p.grad is not None else None,
            "param_sha": sha(p),
        }
    rec["all_grads_finite"] = all(v["grad_finite"] for v in rec["grad_stats"].values())

    # profiler hit evidence: one extra fwd+bwd step (no optimizer)
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).parent))
    import npuprof

    def fwd_bwd():
        x = emb(tok)
        for blk in blocks:
            x = blk(x)
        loss = (x @ head).float().pow(2).mean()
        loss.backward()
        torch.npu.synchronize()

    ks = npuprof.profile_kernels(fwd_bwd, iters=1, warmup=1)
    names = ks["enqueue_names"] + ks["device_kernel_names"]
    rec["fwd_bwd_kernels_gelu"] = [k[:80] for k in names if "gelu" in k.lower()]
    rec["fwd_bwd_kernels_sample"] = [k[:60] for k in names[:6]]

    with open(args.out, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("config", "tree_label", "params_all_npu_before_optim", "grads_all_on_npu", "losses", "fwd_bwd_kernels_gelu")})[:400])


if __name__ == "__main__":
    main()

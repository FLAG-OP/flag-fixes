#!/usr/bin/env python3
"""Run one step-0 with native or fixed GELU only, from a fixed initial state."""
import argparse
import hashlib
import json
import os

import torch


def digest(t):
    h = hashlib.sha256()
    h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--initial", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-state", required=True)
    ap.add_argument("--mode", choices=["native", "fixed"], required=True)
    ap.add_argument("--tree", default="/workspace/FlagScale")
    ap.add_argument("--log", default=None)
    ap.add_argument("--fallback-layer1", action="store_true")
    ap.add_argument("--fixed-gelu-except", default=None,
                    help="comma-separated layer indices kept native; all other layers use explicit FlagGems GELU")
    ap.add_argument("--gelu-mix", choices=["native_fwd_fixed_bwd", "fixed_fwd_native_bwd"], default=None)
    ap.add_argument("--shared-qkv-cast", action="store_true",
                    help="cast the attention input to bf16 once per Q/K/V group")
    ap.add_argument("--qkv-cast-mode", choices=["none", "shared", "independent"], default=None,
                    help="attention Q/K/V cast experiment: shared one cast or each projection independent")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bge_numerics_common import build, setup, flaggems_actual, source_hashes, forward_with_capture

    include = "gelu,gelu_backward" if (a.mode == "fixed" and a.fixed_gelu_except is None and a.gelu_mix is None) else None
    dev, _platform, gems = setup(a.tree, "cuda", include, 42)
    init = torch.load(a.initial, map_location="cpu", weights_only=False)
    B = build("/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml", dev)
    cfg, model, processor, named, optimizer = B["cfg"], B["model"], B["processor"], B["named"], B["optimizer"]
    for n, p in named:
        p.data.copy_(init["state_dict"][n].to(device=dev, dtype=p.dtype))
    torch.set_rng_state(init["rng_cpu"])
    torch.cuda.set_rng_state_all(init["rng_cuda"])
    accum = int(init["accum"])
    dtype_name = str(cfg.model.get("torch_dtype", "bf16"))
    max_grad_norm = float(cfg.optimizer.get("max_grad_norm", 0) or 0)
    task, temperature = str(cfg.task), float(cfg.temperature)
    from flagscale.train.train_retrieval import autocast_context

    qkv_mode = a.qkv_cast_mode or ("shared" if a.shared_qkv_cast else "none")
    qkv_stats = {"mode": qkv_mode, "layers": 0, "shared_hits": 0, "independent_casts": 0} if qkv_mode != "none" else None
    if qkv_mode != "none":
        from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaSdpaSelfAttention

        def install(module):
            if getattr(module, "_shared_qkv_installed", False):
                return
            qkv_stats["layers"] += 1
            for child_name in ("query", "key", "value"):
                lin = getattr(module, child_name, None)
                if lin is None:
                    continue
                orig_linear = lin.forward
                def linear_forward(x, orig_linear=orig_linear, owner=module, mode=qkv_mode):
                    shared = getattr(owner, "_shared_qkv_cast", None)
                    if shared is not None and shared[0] is x and shared[1] == x._version:
                        x = shared[2]
                        if qkv_stats is not None:
                            qkv_stats["shared_hits"] += 1
                    elif mode == "independent" and x.dtype == torch.float32:
                        x = x.to(torch.bfloat16)
                        if qkv_stats is not None:
                            qkv_stats["independent_casts"] += 1
                    return orig_linear(x)
                lin.forward = linear_forward
            orig_attn = module.forward
            def attn_forward(hidden_states, *args, **kwargs):
                module._shared_qkv_cast = None
                if qkv_mode == "shared" and hidden_states.dtype == torch.float32:
                    module._shared_qkv_cast = (hidden_states, hidden_states._version,
                                               hidden_states.to(torch.bfloat16))
                try:
                    return orig_attn(hidden_states, *args, **kwargs)
                finally:
                    module._shared_qkv_cast = None
            module.forward = attn_forward
            module._shared_qkv_installed = True

        for m in model.modules():
            if isinstance(m, XLMRobertaSdpaSelfAttention):
                install(m)

    if a.gelu_mix is not None:
        import flag_gems

        class NativeFwdFixedBwd(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return torch.nn.functional.gelu(x)

            @staticmethod
            def backward(ctx, dy):
                x, = ctx.saved_tensors
                return flag_gems.gelu_backward(dy, x)

        class FixedFwdNativeBwd(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return flag_gems.gelu(x)

            @staticmethod
            def backward(ctx, dy):
                x, = ctx.saved_tensors
                with torch.enable_grad():
                    xg = x.detach().clone().requires_grad_(True)
                    y = torch.nn.functional.gelu(xg)
                    dx, = torch.autograd.grad(y, xg, dy)
                return dx

        fn_cls = NativeFwdFixedBwd if a.gelu_mix == "native_fwd_fixed_bwd" else FixedFwdNativeBwd

        class MixedGELU(torch.nn.Module):
            def forward(self, x):
                return fn_cls.apply(x)

        for i in range(24):
            model.get_submodule(f"backbone.encoder.layer.{i}.intermediate").intermediate_act_fn = MixedGELU()
    if a.fixed_gelu_except is not None:
        import flag_gems

        class FixedGELU(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return flag_gems.gelu(x)

            @staticmethod
            def backward(ctx, dy):
                x, = ctx.saved_tensors
                return flag_gems.gelu_backward(dy, x)

        class FixedGELUModule(torch.nn.Module):
            def forward(self, x):
                return FixedGELU.apply(x)

        except_layers = {int(v) for v in a.fixed_gelu_except.split(",") if v.strip()}
        for i in range(24):
            if i not in except_layers:
                model.get_submodule(f"backbone.encoder.layer.{i}.intermediate").intermediate_act_fn = FixedGELUModule()
    if a.fallback_layer1:
        class NativeGELU(torch.nn.Module):
            def forward(self, x):
                return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))
        model.get_submodule("backbone.encoder.layer.1.intermediate").intermediate_act_fn = NativeGELU()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_losses, logits = [], []
    for batch in init["batches"]:
        with autocast_context(dev, dtype_name):
            cap = forward_with_capture(model, batch, dev, temperature)
        (cap["loss"] / accum).backward()
        micro_losses.append(float(cap["loss"].detach()))
        logits.append(cap["logits"].detach().float().cpu())
    grads = {n: p.grad.detach().float().cpu() for n, p in named if p.grad is not None}
    grad_global = sum(float(g.norm()) ** 2 for g in grads.values()) ** 0.5
    if max_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_([p for _, p in named], max_grad_norm)
    pre = {n: p.detach().float().cpu().clone() for n, p in named}
    optimizer.step()
    delta = {}
    for n, p in named:
        d = p.detach().float().cpu() - pre[n]
        if d.numel() > 0:
            delta[n] = d
    out = {
        "mode": a.mode, "seed": init["seed"], "tree": a.tree,
        "device": str(dev), "dtype": dtype_name, "accum": accum,
        "input_fingerprint": init["input_fingerprint"],
        "initial_param_sha16": init["initial_param_sha16"],
        "micro_losses": [round(v, 6) for v in micro_losses],
        "loss": round(sum(micro_losses) / len(micro_losses), 6),
        "grad_norm_preclip": round(grad_global, 8),
        "grad_sha16": digest(torch.cat([g.reshape(-1) for g in grads.values()])),
        "optimizer_impl": {"fused": bool(optimizer.param_groups[0].get("fused", False))},
        "flaggems_actual": flaggems_actual(),
        "source_hashes": source_hashes(a.tree, None),
        "registration_log": a.log,
        "layers": {"logits": [list(l.shape) for l in logits]},
        "qkv_cast": qkv_stats,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    torch.save({"logits": logits, "grads": grads, "param_delta": delta}, a.save_state)
    print(f"saved {a.out} mode={a.mode} loss={out['loss']} grad={out['grad_norm_preclip']} "
          f"fused={out['optimizer_impl']['fused']} fp={out['input_fingerprint']} "
          f"gems={out['flaggems_actual'].get('module')}", flush=True)


if __name__ == "__main__":
    main()

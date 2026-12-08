"""Ascend 910C problem29 AdamW: stock vs torch fused=True (5-step trajectory).

torch fused AdamW requires a CUDA-capable device with supported dtypes; on
NPU it routes through torch_npu's fused path. Vendor guard context (PR3 /
adamw-fused fix): fused selection is KunlunXIN-gated in FlagScale; on other
platforms stock is default. This probe measures whether fused AdamW works on
910C and matches stock trajectories — evidence only, the vendor whitelist is
NOT changed by this validation.

Verdicts are recorded per dtype (fused unsupported / stock divergence are
findings, not harness failures); exit is non-zero only if stock itself fails
(harness-level problem).

NOTE: the harness ALSO runs under FlagGems enable in the perf probe — with
full enable, torch fused adamw routes to FlagGems' registered _fused_adam_
triton kernels (see probe1 adamw_registered). This script runs NATIVE (no
flag_gems import).
"""
import argparse
import json
import math
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()

OUT = {"torch": torch.__version__, "torch_npu": __import__("torch_npu").__version__, "device": torch.npu.get_device_name(0)}


def run(opt_kind, dtype, steps=5):
    dt = getattr(torch, dtype)
    g = torch.Generator(device="cpu").manual_seed(1234)
    p = torch.nn.Parameter((torch.randn([1024, 1024], generator=g, dtype=torch.float32)).to(dt).to("npu").requires_grad_(True))
    x0 = (torch.randn([4096, 1024], generator=g, dtype=torch.float32)).to(dt).to("npu")
    wref = (torch.randn([1, 1024], generator=g, dtype=torch.float32)).to(dt).to("npu")
    torch.npu.synchronize()
    kw = dict(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    if opt_kind == "fused":
        kw["fused"] = True
    elif opt_kind == "foreach":
        kw["foreach"] = True
    opt = torch.optim.AdamW([p], **kw)
    losses = []
    for st in range(steps):
        loss = ((x0 @ p.t() - wref) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.npu.synchronize()
        losses.append(float(loss.detach()))
    return {"losses": losses}


def rel_diff(a, b):
    diffs = [abs(x - y) / max(1.0, abs(x), abs(y)) for x, y in zip(a, b)]
    return max(diffs)


for dtype in ("float32", "bfloat16", "float16"):
    OUT[dtype] = {}
    stock_ok = True
    for kind in ("stock", "fused"):
        try:
            OUT[dtype][kind] = run(kind, dtype)
        except Exception as e:
            OUT[dtype][kind] = {"error": f"{type(e).__name__}: {e}"}
    s, f = OUT[dtype].get("stock", {}), OUT[dtype].get("fused", {})
    if "error" in s:
        OUT[dtype]["verdict"] = f"harness: stock-unusable: {s['error'][:150]}"
        stock_ok = False
    elif "error" in f:
        OUT[dtype]["verdict"] = f"fused-unusable-on-torch_npu: {f['error'][:150]}"
    elif any(math.isnan(v) for v in s["losses"]):
        OUT[dtype]["verdict"] = "stock-loss-diverged-nan (fused finite: %s); trajectory comparison N/A" % (not any(math.isnan(v) for v in f["losses"]))
    else:
        rd = rel_diff(s["losses"], f["losses"])
        OUT[dtype]["max_rel_loss_diff_stock_vs_fused"] = rd
        OUT[dtype]["verdict"] = "consistent" if rd <= 1e-5 else "loss-trajectory-differs"

OUT["overall"] = "harness-ok" if stock_ok else "harness-failed"
with open(args.out, "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps({d: {"verdict": OUT[d].get("verdict"), "losses_stock": OUT[d].get("stock", {}).get("losses"), "losses_fused": OUT[d].get("fused", {}).get("losses")} for d in ("float32", "bfloat16", "float16")}, indent=1))
sys.exit(0 if stock_ok else 1)

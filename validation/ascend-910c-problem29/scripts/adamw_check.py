"""Ascend 910C problem29 AdamW: stock vs torch fused=True (5-step trajectory).

Review round 1 corrections (PR #25):
  - previous harness used parameters ~N(0,1) with a mean-over-4.2M loss: in
    bf16 the lr-scale update was below the param ulp (~7.8e-3 at 1.0) so both
    losses sat at 1024.0 and the comparison was vacuous; the "bf16 fused
    unusable" claim came from a harness bug (CPU `randn(dtype=bf16)`), not the
    platform — direct verification: fused bf16 works (3/3 trials).
  - harness geometry now yields REPRESENTABLE updates and moments for all
    three dtypes: params N(0, 0.02) (ulp(0.02) ~= 7.6e-5 << lr 1e-3),
    loss = sum over an 8-row batch (grads O(1); dL/dy ~ O(1) so the fp16
    backward does not FTZ, unlike the mean-over-65536 variant where dL/dy
    ~3e-5 flushed to zero — measured).
  - per-step losses, parameter deltas, finiteness of loss/param on BOTH sides,
    and the first/second moments (exp_avg / exp_avg_sq, max_abs + sha) are
    recorded and compared; a NaN on either side is classified, never scored
    "consistent".
  - fp16 stock AdamW on torch_npu 2.10 diverges (step-1 update reaches inf,
    then NaN) in BOTH harness scales measured (old mean harness and this one);
    fused fp16 stays finite. This is recorded as a known platform finding for
    float16 and does not fail the harness; non-finite in fp32/bf16 (or a
    non-finite FUSED fp16) does fail.

Vendor guard context unchanged: fused selection stays KunlunXIN-gated in
FlagScale; this probe records platform capability, it does not change the
`_FUSED_ADAMW_VALIDATED_VENDORS` set.
"""
import argparse
import hashlib
import json
import math
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()

OUT = {"torch": torch.__version__, "torch_npu": __import__("torch_npu").__version__, "device": torch.npu.get_device_name(0)}
# declared tolerances: losses/param-deltas are user-visible trajectory quantities;
# moments are accumulated with different orderings in the two implementations
# (observed fp32 exp_avg_sq scale-relative diff 1.28e-5 => moment tol 1e-4).
TOL = {
    "float32": {"losses": 1e-5, "delta": 1e-5, "moments": 1e-4},
    "bfloat16": {"losses": 1e-2, "delta": 1e-2, "moments": 1e-2},
    "float16": {"losses": 1e-2, "delta": 1e-2, "moments": 1e-2},
}


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def run(opt_kind, dtype, steps=5):
    dt = getattr(torch, dtype)
    g = torch.Generator(device="cpu").manual_seed(1234)
    p = torch.nn.Parameter((torch.randn([1024, 1024], generator=g, dtype=torch.float32) * 0.02).to(dt).to("npu").requires_grad_(True))
    x0 = (torch.randn([8, 1024], generator=g, dtype=torch.float32)).to(dt).to("npu")
    wref = (torch.randn([1, 1024], generator=g, dtype=torch.float32)).to(dt).to("npu")
    torch.npu.synchronize()
    kw = dict(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    if opt_kind == "fused":
        kw["fused"] = True
    opt = torch.optim.AdamW([p], **kw)
    rec = {"losses": [], "param_delta_maxabs": [], "loss_finite": [], "param_finite": [], "param_sha_steps": []}
    prev = p.detach().clone()
    for st in range(steps):
        loss = ((x0 @ p.t() - wref) ** 2).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.npu.synchronize()
        loss_v = float(loss.detach())
        delta = float((p.detach() - prev).abs().max()) if prev.numel() else 0.0
        prev = p.detach().clone()
        rec["losses"].append(loss_v)
        rec["param_delta_maxabs"].append(delta)
        rec["loss_finite"].append(math.isfinite(loss_v))
        rec["param_finite"].append(bool(torch.isfinite(p).all().item()))
        rec["param_sha_steps"].append(sha(p))
    st_state = opt.state.get(p, {})
    for key in ("exp_avg", "exp_avg_sq"):
        t = st_state.get(key)
        if t is not None:
            rec[key] = {"dtype": str(t.dtype).replace("torch.", ""), "max_abs": float(t.abs().max()),
                        "sha": sha(t), "finite": bool(torch.isfinite(t).all().item()),
                        "allclose_vs": None}
            rec[key]["_tensor_cpu"] = t.detach().float().cpu()
        else:
            rec[key] = {"missing": True}
    return rec


def rel_diff(a, b):
    return max((abs(x - y) / max(1e-300, abs(x), abs(y)) for x, y in zip(a, b)), default=0.0)


def moment_diff(s, f, key):
    """scale-relative max abs diff: max|a-b| / max|a| (element-wise relative error is
    meaningless on moment entries that are near zero by cancellation)."""
    a = s.get(key, {}).pop("_tensor_cpu", None)
    b = f.get(key, {}).pop("_tensor_cpu", None)
    if a is None or b is None:
        return None
    scale = float(a.abs().max().clamp_min(1e-30))
    d = (a - b).abs().max()
    return {"scale_relative_max_diff": float(d) / scale, "abs_max_diff": float(d), "tensor_max_abs": scale}


for dtype in ("float32", "bfloat16", "float16"):
    OUT[dtype] = {}
    for kind in ("stock", "fused"):
        try:
            OUT[dtype][kind] = run(kind, dtype)
        except Exception as e:
            import traceback
            OUT[dtype][kind] = {"error": f"{type(e).__name__}: {e}", "traceback_tail": traceback.format_exc()[-600:]}
    s, f = OUT[dtype].get("stock", {}), OUT[dtype].get("fused", {})
    verdict = {}
    if "error" in s:
        verdict = {"verdict": "harness-error: stock failed", "detail": s["error"][:200]}
    elif "error" in f:
        verdict = {"verdict": "harness-error: fused failed", "detail": f["error"][:200]}
    else:
        stock_finite = all(s["loss_finite"]) and all(s["param_finite"])
        fused_finite = all(f["loss_finite"]) and all(f["param_finite"])
        verdict["stock_all_finite"] = bool(stock_finite)
        verdict["fused_all_finite"] = bool(fused_finite)
        verdict["stock_first_nonfinite_step"] = next((i for i, ok in enumerate(s["loss_finite"]) if not ok), None)
        if stock_finite and fused_finite:
            rl = rel_diff(s["losses"], f["losses"])
            rd = rel_diff(s["param_delta_maxabs"], f["param_delta_maxabs"])
            rm1 = moment_diff(s, f, "exp_avg")
            rm2 = moment_diff(s, f, "exp_avg_sq")
            tol = TOL[dtype]
            maxabs_m1 = rel_diff([s["exp_avg"]["max_abs"]], [f["exp_avg"]["max_abs"]])
            maxabs_m2 = rel_diff([s["exp_avg_sq"]["max_abs"]], [f["exp_avg_sq"]["max_abs"]])
            ok = (
                rl <= tol["losses"]
                and rd <= tol["delta"]
                and (rm1 is None or rm1["scale_relative_max_diff"] <= tol["moments"])
                and (rm2 is None or rm2["scale_relative_max_diff"] <= tol["moments"])
            )
            verdict.update({
                "losses_rel_diff": rl, "param_delta_rel_diff": rd,
                "exp_avg_scale_relative_diff": rm1, "exp_avg_sq_scale_relative_diff": rm2,
                "exp_avg_maxabs_rel_diff": maxabs_m1, "exp_avg_sq_maxabs_rel_diff": maxabs_m2,
                "declared_tol": tol,
                "verdict": "consistent-within-declared-tolerance" if ok else "trajectory-differs",
            })
        elif dtype == "float16" and fused_finite and not stock_finite:
            verdict["verdict"] = "stock-non-finite (known platform finding; fused finite)"
            verdict["stock_evidence"] = {
                "losses": s["losses"], "param_delta_maxabs": s["param_delta_maxabs"],
                "loss_finite": s["loss_finite"],
                "note": "stock fp16 update reaches inf at step 1 then NaN; reproduced in both harness scales measured",
            }
            verdict["fused_losses"] = f["losses"]
            verdict["fused_param_delta_maxabs"] = f["param_delta_maxabs"]
        else:
            verdict["verdict"] = "non-finite-trajectory (unexpected side)"
    OUT[dtype]["verdict"] = verdict

ACCEPTABLE = ("consistent-within-declared-tolerance", "stock-non-finite (known platform finding; fused finite)")
# drop the compare-only tensors before serialization (any path not covered by moment_diff)
for dtype in ("float32", "bfloat16", "float16"):
    for kind in ("stock", "fused"):
        r = OUT[dtype].get(kind, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if isinstance(r.get(key), dict):
                r[key].pop("_tensor_cpu", None)
all_ok = all(OUT[d]["verdict"].get("verdict") in ACCEPTABLE for d in ("float32", "bfloat16", "float16"))
OUT["summary"] = {"harness_ok": bool(all_ok),
                  "per_dtype": {d: OUT[d]["verdict"].get("verdict") for d in ("float32", "bfloat16", "float16")},
                  "acceptable_outcomes": list(ACCEPTABLE)}
with open(args.out, "w") as f:
    json.dump(OUT, f, indent=1, default=lambda o: f"<{type(o).__name__}>")
print(json.dumps({d: {"verdict": OUT[d]["verdict"], "losses_stock": OUT[d].get("stock", {}).get("losses"),
                      "losses_fused": OUT[d].get("fused", {}).get("losses"),
                      "delta_stock": OUT[d].get("stock", {}).get("param_delta_maxabs"),
                      "delta_fused": OUT[d].get("fused", {}).get("param_delta_maxabs")} for d in ("float32", "bfloat16", "float16")}, indent=1))
sys.exit(0 if all_ok else 1)

#!/usr/bin/env python3
"""Optimizer replay with fixed gradients (issue #9 section 3.2).

Separates the optimizer's own error from forward/backward error and trajectory divergence.

capture   Run K real optimizer steps in the native configuration through the trainer's blocks
          (loss / accumulation / clip / step / lr schedule) and save, per step, the post-clip
          gradients that the optimizer consumed, the lr, and the native run's own params /
          exp_avg / exp_avg_sq / step after the step.  Also the initial params.

replay    Feed exactly those gradients to a stock AdamW and to the fused AdamW on the device
          (same hyper-parameters, same per-step lr), and to two CPU references written in fp64
          from the same bf16-rounded inputs:  R1 = pure fp64 recurrence;  R2 = fp64 arithmetic
          with bf16 storage after every step (what an ideal bf16-state implementation would do).
          Per step and per tensor: max |diff|, relative L2 difference, non-finite counts, step
          counters.  R2 vs R1 is the cost of bf16 storage;  device vs R2 is the kernel's own
          arithmetic;  fused vs stock is the deployment question.  The stock replay must
          reproduce the captured native trajectory bit for bit, or the replay is not faithful.
          Two extra cases on the device:  a parameter without a gradient for the first steps, and
          a replay that starts from a non-zero momentum state (the captured state after step 3).

    python3 optimizer_replay.py capture --label native --flagscale-root /workspace/FlagScale-stock --out DIR --steps 6
    python3 optimizer_replay.py replay --capture DIR/native/capture.pt --out out.json
    python3 optimizer_replay.py --selftest        (CPU: the fp64 reference against torch's fp64 AdamW)

Exit 0  replay complete, stock replay == capture, no non-finite value
Exit 1  any of those fails
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------------ references
def adamw_ref_fp64(p0: torch.Tensor, grads: list, lr_list: list, wd: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8,
                   bf16_storage: bool = False) -> dict:
    """torch.optim.AdamW's recurrence (weight decay, then m, v, step, bias-corrected update) in fp64.

    Inputs are the bf16-rounded values cast to fp64 -- exactly what the device consumed.  With
    bf16_storage the parameters and the two moments are rounded to bf16 after every step and the
    next step reads the rounded values, as a bf16-state implementation does.
    """
    p = p0.detach().to(torch.float64).clone()
    m, v, t = torch.zeros_like(p), torch.zeros_like(p), 0
    out = {"params": [], "m": [], "v": [], "steps": [], "update_norm": []}
    store = (lambda x: x.to(torch.bfloat16).to(torch.float64)) if bf16_storage else (lambda x: x)
    for g_bf16, lr in zip(grads, lr_list):
        if g_bf16 is None:
            # torch.optim.AdamW skips a parameter whose grad is None: no decay, no moment update,
            # no step-counter increment.  The pooler weights of this model are in that class.
            out["params"].append(p.clone())
            out["m"].append(m.clone() if t > 0 else None)
            out["v"].append(v.clone() if t > 0 else None)
            out["steps"].append(t if t > 0 else None)
            out["update_norm"].append(0.0)
            continue
        g = g_bf16.detach().to(torch.float64)
        before = p.clone()
        p = p * (1.0 - lr * wd)
        m = m + (1.0 - b1) * (g - m)
        v = v * b2 + (1.0 - b2) * g * g
        t += 1
        step_size = lr / (1.0 - b1 ** t)
        denom = (v.sqrt() / math.sqrt(1.0 - b2 ** t)) + eps
        p = p - step_size * m / denom
        p, m, v = store(p), store(m), store(v)
        out["params"].append(p.clone()); out["m"].append(m.clone()); out["v"].append(v.clone())
        out["steps"].append(t); out["update_norm"].append(float((p - before).norm()))
    return out


def diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Difference with the reference (b) as denominator, checking BOTH sides.

    The earlier version counted non-finite values only in b and divided by the device norm, so a
    device NaN with a finite reference passed (diff([NaN], [1]) returned nonfinite=0).  Here a
    non-finite value on either side, or a non-finite difference, makes every numeric field None and
    is counted in nonfinite; acceptance fails on that count.  A zero reference norm is reported as
    zero_ref and judged by absolute difference (zero_ref_mismatch), never dropped.
    """
    x, y = a.detach().to(torch.float64).cpu().flatten(), b.detach().to(torch.float64).cpu().flatten()
    d = x - y
    nf_a = int((~torch.isfinite(x)).sum())
    nf_b = int((~torch.isfinite(y)).sum())
    nf_d = int((~torch.isfinite(d)).sum())
    total_nf = int(((~torch.isfinite(x)) | (~torch.isfinite(y)) | (~torch.isfinite(d))).sum())
    if total_nf:
        return {"max_abs": None, "diff_norm": None, "ref_norm": None, "l2_rel": None,
                "dev_nonfinite": nf_a, "ref_nonfinite": nf_b, "diff_nonfinite": nf_d,
                "nonfinite": total_nf, "zero_ref": False, "zero_ref_mismatch": False}
    ref_norm, diff_norm = float(y.norm()), float(d.norm())
    max_abs = float(d.abs().max()) if d.numel() else 0.0
    zero_ref = ref_norm == 0.0
    return {"max_abs": max_abs, "diff_norm": diff_norm, "ref_norm": ref_norm,
            "l2_rel": (diff_norm / ref_norm) if ref_norm > 0 else None,
            "ref_nonfinite": 0, "dev_nonfinite": 0, "diff_nonfinite": 0, "nonfinite": 0,
            "zero_ref": zero_ref, "zero_ref_mismatch": bool(zero_ref and diff_norm > 0.0)}


def snapshot(params, optimizer) -> dict:
    """params / exp_avg / exp_avg_sq as CPU copies in their storage dtype, and the step counters.

    Storage dtype is kept (bf16 here) so that digests can be compared with the captured native
    tensors element for element; every difference is taken in fp64 by diff().
    """
    state = {"params": [p.detach().to("cpu", copy=True) for p in params], "m": [], "v": [], "steps": []}
    for p in params:
        s = optimizer.state.get(p, {})
        state["m"].append(s["exp_avg"].detach().to("cpu", copy=True) if "exp_avg" in s else None)
        state["v"].append(s["exp_avg_sq"].detach().to("cpu", copy=True) if "exp_avg_sq" in s else None)
        state["steps"].append(float(s["step"]) if "step" in s else None)
    return state


def compare_snapshots(a: dict, b: dict) -> dict:
    out = {"params": [], "m": [], "v": [], "steps_equal": a["steps"] == b["steps"]}
    for key in ("params", "m", "v"):
        for x, y in zip(a[key], b[key]):
            if x is None and y is None:
                out[key].append(None)
            elif x is None or y is None:
                out[key].append({"presence_mismatch": True})
            else:
                out[key].append(diff(x, y))
    def worst(key):
        vals = [d for d in out[key] if d and d.get("l2_rel") is not None]
        abs_vals = [d for d in out[key] if d and d.get("max_abs") is not None]
        return {"l2_rel_max": max(vals, key=lambda d: d["l2_rel"])["l2_rel"] if vals else None,
                "max_abs": max((d["max_abs"] for d in abs_vals), default=None),
                "nonfinite": sum(d["nonfinite"] for d in out[key] if d and "nonfinite" in d),
                "zero_ref_mismatch": sum(1 for d in out[key] if d and d.get("zero_ref_mismatch")),
                "tensors": len(out[key]),
                "presence_mismatch": sum(1 for d in out[key] if d and d.get("presence_mismatch"))}
    out["worst"] = {k: worst(k) for k in ("params", "m", "v")}
    return out


def digest(t: torch.Tensor | None) -> str:
    if t is None:
        return "none"
    return hashlib.sha256(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


# -------------------------------------------------------------------------------------------- capture
def capture(a) -> int:
    from bge_numerics_common import build, env_snapshot, optimizer_impl, setup, source_hashes
    from flagscale.train.losses.retrieval import loss_for_batch
    from flagscale.train.train_retrieval import autocast_context, build_lr_scheduler

    dev, platform, gems_enabled = setup(a.flagscale_root, "cuda", None, 42)
    os.makedirs(os.path.join(a.out, a.label), exist_ok=True)
    B = build(a.conf, dev)
    cfg, model, processor, named, optimizer = B["cfg"], B["model"], B["processor"], B["named"], B["optimizer"]
    trainable = [p for _, p in named]
    accum, dtype_name, temperature = int(cfg.gradient_accumulation_steps), str(cfg.model.get("torch_dtype", "bf16")), float(cfg.temperature)
    max_grad_norm = float(cfg.optimizer.get("max_grad_norm", 0) or 0)
    lr_scheduler, _, _ = build_lr_scheduler(cfg.optimizer, optimizer, total_steps=cfg.optimizer.get("lr_decay_steps") or None)
    group = optimizer.param_groups[0]
    hyper = {"lr": group["lr"], "weight_decay": group["weight_decay"], "betas": list(group["betas"]), "eps": group["eps"]}
    stream = iter(B["loaders"][0])
    cap = {"meta": {"label": a.label, "steps": a.steps, "names": [n for n, _ in named], "hyper": hyper,
                    "optimizer_impl": optimizer_impl(optimizer), "env_snapshot": env_snapshot(),
                    "source_hashes": source_hashes(a.flagscale_root, None), "losses": [], "lr_used": []},
           "params0": [p.detach().to("cpu", copy=True) for p in trainable], "grads": [], "after": []}
    assert cap["meta"]["optimizer_impl"]["fused"] is False, "capture must run the stock optimizer (native)"
    for step in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(accum):
            batch = next(stream)
            with autocast_context(dev, dtype_name):
                raw_loss = loss_for_batch(model, processor, str(cfg.task), batch, dev, temperature)
            (raw_loss / accum).backward()
            losses.append(float(raw_loss.detach()))
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        cap["meta"]["lr_used"].append(group["lr"])
        cap["grads"].append([p.grad.detach().to("cpu", copy=True) if p.grad is not None else None for p in trainable])
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()
        torch.cuda.synchronize()
        after = {"params": [p.detach().to("cpu", copy=True) for p in trainable], "m": None, "v": None,
                 "steps": [float(optimizer.state[p]["step"]) if p in optimizer.state and "step" in optimizer.state[p] else None for p in trainable]}
        if step == 2:  # the non-zero-momentum case restarts from after step 3
            after["m"] = [optimizer.state[p]["exp_avg"].to("cpu", copy=True) if p in optimizer.state and "exp_avg" in optimizer.state[p] else None for p in trainable]
            after["v"] = [optimizer.state[p]["exp_avg_sq"].to("cpu", copy=True) if p in optimizer.state and "exp_avg_sq" in optimizer.state[p] else None for p in trainable]
        cap["after"].append(after)
        cap["meta"]["losses"].append(losses)
        print(f"capture step {step}: loss {sum(losses) / len(losses):.6f} lr {cap['meta']['lr_used'][-1]:.3e} "
              f"grads {sum(g is not None for g in cap['grads'][-1])}/{len(trainable)}", flush=True)
    path = os.path.join(a.out, a.label, "capture.pt")
    torch.save(cap, path)
    json.dump({k: cap["meta"][k] for k in ("label", "steps", "hyper", "optimizer_impl", "lr_used", "losses")} | {"path": path, "grad_none_params": [n for n, g in zip(cap["meta"]["names"], cap["grads"][0]) if g is None]},
              open(os.path.join(a.out, a.label, "capture.json"), "w"), indent=1)
    print(f"saved {path} ({os.path.getsize(path) / 2**30:.1f} GiB)", flush=True)
    return 0


# --------------------------------------------------------------------------------------------- replay
def run_device(params, grads, lr_list, hyper, fused: bool, dev, state0=None):
    opt = torch.optim.AdamW(params, lr=hyper["lr"], weight_decay=hyper["weight_decay"], betas=tuple(hyper["betas"]), eps=hyper["eps"], fused=fused)
    if state0 is not None:
        for p, m0, v0, s0 in zip(params, state0["m"], state0["v"], state0["steps"]):
            if m0 is None:
                continue
            opt.state[p]["exp_avg"] = m0.to(dev).to(params[0].dtype).clone()
            opt.state[p]["exp_avg_sq"] = v0.to(dev).to(params[0].dtype).clone()
            opt.state[p]["step"] = torch.tensor(float(s0), device=dev) if fused else torch.tensor(float(s0))
    snaps = []
    for grads_t, lr in zip(grads, lr_list):
        for group in opt.param_groups:
            group["lr"] = lr
        for p, g in zip(params, grads_t):
            p.grad = g.to(dev).clone() if g is not None else None
        opt.step()
        torch.cuda.synchronize()
        snaps.append(snapshot(params, opt))
    return snaps, opt


def replay(a) -> int:
    dev = torch.device("cuda")
    cap = torch.load(a.capture, weights_only=False, mmap=True)
    names, hyper = cap["meta"]["names"], cap["meta"]["hyper"]
    K = len(cap["grads"])
    results = {"capture": a.capture, "steps": K, "hyper": hyper, "capture_optimizer_impl": cap["meta"]["optimizer_impl"],
               "lr_used": cap["meta"]["lr_used"], "params": len(names), "cases": {}}
    failures = []

    # ---- the real sequence: stock / fused on the device, R1 / R2 in fp64 on the CPU
    stock_snaps, stock_opt = run_device([p.to(dev).clone() for p in cap["params0"]], cap["grads"], cap["meta"]["lr_used"], hyper, False, dev)
    fused_snaps, fused_opt = run_device([p.to(dev).clone() for p in cap["params0"]], cap["grads"], cap["meta"]["lr_used"], hyper, True, dev)
    results["stock_fused_flag"] = bool(stock_opt.param_groups[0].get("fused", False))
    results["fused_fused_flag"] = bool(fused_opt.param_groups[0].get("fused", False))
    if not results["fused_fused_flag"]:
        failures.append("fused=True was not taken by this torch build")
    per_step = [{"step": t + 1, "lr": cap["meta"]["lr_used"][t], "rows": []} for t in range(K)]
    for t in range(K):
        # faithfulness: the stock replay must reproduce what the native run did with the same gradients
        same = all(digest(x) == digest(y) for x, y in zip(stock_snaps[t]["params"], cap["after"][t]["params"]))
        per_step[t]["stock_replay_equals_capture"] = same
        if not same:
            failures.append(f"stock replay differs from the captured native trajectory at step {t + 1}")
        per_step[t]["stock_vs_fused"] = compare_snapshots(stock_snaps[t], fused_snaps[t])
    total_elements = sum(p.numel() for p in cap["params0"])
    for i, (p0, name) in enumerate(zip(cap["params0"], names)):
        grads_i = [cap["grads"][s][i] for s in range(K)]
        r1 = adamw_ref_fp64(p0, grads_i, cap["meta"]["lr_used"], hyper["weight_decay"], *hyper["betas"], hyper["eps"], bf16_storage=False)
        r2 = adamw_ref_fp64(p0, grads_i, cap["meta"]["lr_used"], hyper["weight_decay"], *hyper["betas"], hyper["eps"], bf16_storage=True)
        for t in range(K):
            st, fu = stock_snaps[t], fused_snaps[t]
            prev = cap["params0"][i] if t == 0 else stock_snaps[t - 1]["params"][i]
            per_step[t]["rows"].append({
                "name": name,
                "stock_vs_R2": diff(st["params"][i], r2["params"][t]), "fused_vs_R2": diff(fu["params"][i], r2["params"][t]),
                "stock_vs_R1": diff(st["params"][i], r1["params"][t]), "fused_vs_R1": diff(fu["params"][i], r1["params"][t]),
                "R2_vs_R1": diff(r2["params"][t], r1["params"][t]),
                "m_stock_vs_R2": diff(st["m"][i], r2["m"][t]) if (st["m"][i] is not None and r2["m"][t] is not None) else None,
                "m_fused_vs_R2": diff(fu["m"][i], r2["m"][t]) if (fu["m"][i] is not None and r2["m"][t] is not None) else None,
                "v_stock_vs_R2": diff(st["v"][i], r2["v"][t]) if (st["v"][i] is not None and r2["v"][t] is not None) else None,
                "v_fused_vs_R2": diff(fu["v"][i], r2["v"][t]) if (fu["v"][i] is not None and r2["v"][t] is not None) else None,
                "ideal_update_norm_R1": r1["update_norm"][t], "bf16_storage_update_norm_R2": r2["update_norm"][t],
                "changed_elements_stock": int((st["params"][i] != prev).sum()),
                "step_stock": st["steps"][i], "step_fused": fu["steps"][i], "step_R": r2["steps"][t]})
        del r1, r2
    for t in range(K):
        rec, ref_rows = per_step[t], per_step[t]["rows"]
        s = {}
        labels = ("stock_vs_R2", "fused_vs_R2", "stock_vs_R1", "fused_vs_R1", "R2_vs_R1",
                  "m_stock_vs_R2", "m_fused_vs_R2", "v_stock_vs_R2", "v_fused_vs_R2")
        for label in labels:
            rows = [r[label] for r in ref_rows if r.get(label)]
            rel = [x["l2_rel"] for x in rows if x["l2_rel"] is not None]
            abs_vals = [x["max_abs"] for x in rows if x.get("max_abs") is not None]
            s[label] = {"l2_rel_max": max(rel) if rel else None, "max_abs": max(abs_vals, default=None),
                        "nonfinite": sum(x["nonfinite"] for x in rows),
                        "zero_ref": sum(1 for x in rows if x.get("zero_ref")),
                        "zero_ref_mismatch": sum(1 for x in rows if x.get("zero_ref_mismatch")),
                        "tensors": len(rows)}
        s["nonfinite"] = sum(s[label]["nonfinite"] for label in labels)
        s["zero_ref_mismatch"] = sum(s[label]["zero_ref_mismatch"] for label in labels)
        s["step_counter_mismatch"] = sum(1 for r in ref_rows if not (r["step_stock"] == r["step_fused"] == r["step_R"]))
        s["ideal_update_norm_R1"] = math.sqrt(sum(r["ideal_update_norm_R1"] ** 2 for r in ref_rows))
        s["bf16_storage_update_norm_R2"] = math.sqrt(sum(r["bf16_storage_update_norm_R2"] ** 2 for r in ref_rows))
        s["changed_elements_stock"] = sum(r["changed_elements_stock"] for r in ref_rows)
        s["total_elements"] = total_elements
        s["step_counters_equal"] = all(r["step_stock"] == r["step_fused"] == r["step_R"] for r in ref_rows)
        if not s["step_counters_equal"]:
            failures.append(f"step counters differ at step {t + 1}")
        if s["nonfinite"]:
            failures.append(f"non-finite value in a parameter or moment at step {t + 1}")
        if s["zero_ref_mismatch"]:
            failures.append(f"non-zero difference against a zero reference at step {t + 1}")
        rec["summary"] = s
        rec["worst_tensors_stock_vs_R2"] = sorted(((r["stock_vs_R2"]["l2_rel"] or 0.0, r["name"], r["stock_vs_R2"]["ref_norm"]) for r in ref_rows), reverse=True)[:5]
        rec["worst_tensors_fused_vs_R2"] = sorted(((r["fused_vs_R2"]["l2_rel"] or 0.0, r["name"], r["fused_vs_R2"]["ref_norm"]) for r in ref_rows), reverse=True)[:5]
        print(f"replay step {t + 1}: lr {rec['lr']:.3e} stock==capture {rec['stock_replay_equals_capture']} | stock vs R2 l2_rel max {s['stock_vs_R2']['l2_rel_max']:.3e} "
              f"| fused vs R2 {s['fused_vs_R2']['l2_rel_max']:.3e} | fused vs stock {rec['stock_vs_fused']['worst']['params']['l2_rel_max']} "
              f"| R2 vs R1 {s['R2_vs_R1']['l2_rel_max']:.3e} | update R1 {s['ideal_update_norm_R1']:.3e} R2 {s['bf16_storage_update_norm_R2']:.3e} "
              f"| changed(stock) {s['changed_elements_stock']}/{s['total_elements']}", flush=True)
    results["cases"]["real_sequence"] = per_step
    results["param_l2_rel_max"] = {key: max((r["summary"][key]["l2_rel_max"] for r in per_step
                                             if r["summary"][key]["l2_rel_max"] is not None), default=None)
                                   for key in ("stock_vs_R2", "fused_vs_R2", "R2_vs_R1")}

    # ---- case A: a parameter without a gradient for the first two steps (device, both impls)
    torch.manual_seed(0)
    g = torch.Generator("cpu").manual_seed(7)
    pA = [torch.randn(4096, 1024, generator=g).bfloat16().to(dev), torch.randn(1024, generator=g).bfloat16().to(dev)]
    gradsA = [[None, torch.randn(1024, generator=g).bfloat16().to(dev)], [None, torch.randn(1024, generator=g).bfloat16().to(dev)]] + \
             [[torch.randn(4096, 1024, generator=g).bfloat16().to(dev), torch.randn(1024, generator=g).bfloat16().to(dev)] for _ in range(3)]
    initA = [p.detach().to("cpu").clone() for p in pA]   # snapshots are CPU copies
    caseA = {}
    for fused in (False, True):
        ps = [p.detach().clone() for p in pA]
        snaps, opt = run_device(ps, gradsA, [hyper["lr"]] * 5, hyper, fused, dev)
        present = [snaps[i]["m"][0] is not None for i in range(5)]
        caseA["fused" if fused else "stock"] = {
            "untouched_while_no_grad": all(torch.equal(snaps[i]["params"][0], initA[0]) for i in range(2)),
            "first_update_at_step": next((i + 1 for i in range(5) if not torch.equal(snaps[i]["params"][0], initA[0])), None),
            "steps_param0": snaps[-1]["steps"][0], "steps_param1": snaps[-1]["steps"][1],
            "state_present_param0": present,
            "state_created_only_with_grad": present == [False, False, True, True, True]}
    results["cases"]["no_grad_param"] = caseA
    print("no-grad case:", caseA, flush=True)

    # ---- case B: start from the captured non-zero momentum after step 3 (device, both impls), steps 4..K
    if K >= 5:
        start = 3
        state0 = cap["after"][start - 1]
        init = cap["after"][start - 1]["params"]
        gradsB, lrsB = cap["grads"][start:], cap["meta"]["lr_used"][start:]
        caseB = {}
        snaps = {}
        for fused in (False, True):
            snaps["fused" if fused else "stock"], _ = run_device([p.to(dev).clone() for p in init], gradsB, lrsB, hyper, fused, dev, state0=state0)
        rows = []
        for t in range(len(gradsB)):
            comp = compare_snapshots(snaps["stock"][t], snaps["fused"][t])
            rows.append({"step": start + t + 1, "stock_vs_fused": comp["worst"]["params"], "m": comp["worst"]["m"], "v": comp["worst"]["v"], "steps_equal": comp["steps_equal"],
                         "stock_params_equal_capture": all(digest(x) == digest(y) for x, y in zip(snaps["stock"][t]["params"], cap["after"][start + t]["params"])),
                         "captured_native_m_equals_stock_m": (
                             None if cap["after"][start + t]["m"] is None else
                             all((m is None and n is None) or (m is not None and n is not None and digest(m) == digest(n)) for m, n in zip(cap["after"][start + t]["m"], snaps["stock"][t]["m"])))})
        results["cases"]["nonzero_momentum"] = rows
        print("non-zero momentum case:", [(r["step"], r["stock_vs_fused"]["l2_rel_max"], r["captured_native_m_equals_stock_m"]) for r in rows], flush=True)
    results["failures"] = failures
    if a.compact:
        for rec in per_step:
            rec.pop("rows", None)
            rec.pop("worst_tensors_stock_vs_R2", None)
            rec.pop("worst_tensors_fused_vs_R2", None)
            rec.pop("stock_vs_fused", None)
        results["compact"] = "per-tensor rows omitted; rerun without --compact to keep them"
    json.dump(results, open(a.out, "w"), indent=1)
    print(f"saved {a.out}; failures={failures}; exit {1 if failures else 0}", flush=True)
    return 1 if failures else 0


def selftest() -> int:
    """The fp64 reference must agree with torch's own fp64 AdamW (CPU) to rounding error."""
    torch.manual_seed(1)
    p0 = torch.randn(1000, dtype=torch.float64)
    grads = [torch.randn(1000, dtype=torch.float64) for _ in range(6)]
    lrs = [1e-3 * (1 + t) / 6 for t in range(6)]
    hyper = {"lr": 1e-3, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8}
    ps = [p0.clone()]
    opt = torch.optim.AdamW(ps, lr=hyper["lr"], weight_decay=hyper["weight_decay"])
    for g, lr in zip(grads, lrs):
        opt.param_groups[0]["lr"] = lr; ps[0].grad = g; opt.step()
    ref = adamw_ref_fp64(p0, grads, lrs, hyper["weight_decay"])
    d = diff(ps[0], ref["params"][-1]); dm = diff(opt.state[ps[0]]["exp_avg"], ref["m"][-1]); dv = diff(opt.state[ps[0]]["exp_avg_sq"], ref["v"][-1])
    ok = d["l2_rel"] < 1e-12 and dm["l2_rel"] < 1e-10 and dv["l2_rel"] < 1e-10 and float(opt.state[ps[0]]["step"]) == ref["steps"][-1]
    print(f"selftest: fp64 reference vs torch fp64 AdamW: param l2_rel {d['l2_rel']:.2e} m {dm['l2_rel']:.2e} v {dv['l2_rel']:.2e} step {float(opt.state[ps[0]]['step'])} == {ref['steps'][-1]} -> {'OK' if ok else 'FAILED'}")
    # None-grad skip: same lr schedule, the parameter is untouched for two steps and its state
    # is created at the first real gradient with step counter 1.
    grads_none = [None, None] + grads[:4]
    ps2 = [p0.clone()]
    opt2 = torch.optim.AdamW(ps2, lr=hyper["lr"], weight_decay=hyper["weight_decay"])
    for g, lr in zip(grads_none, lrs):
        opt2.param_groups[0]["lr"] = lr; ps2[0].grad = g; opt2.step()
    ref2 = adamw_ref_fp64(p0, grads_none, lrs, hyper["weight_decay"])
    d2 = diff(ps2[0], ref2["params"][-1]); dm2 = diff(opt2.state[ps2[0]]["exp_avg"], ref2["m"][-1])
    untouched = bool(torch.equal(ref2["params"][0], p0) and torch.equal(ref2["params"][1], p0) and ref2["m"][0] is None and ref2["m"][1] is None)
    ok2 = untouched and ref2["steps"][:3] == [None, None, 1] and d2["l2_rel"] < 1e-12 and dm2["l2_rel"] < 1e-10
    print(f"selftest: None-grad skip: untouched {untouched} steps {ref2['steps'][:3]} param l2_rel {d2['l2_rel']:.2e} -> {'OK' if ok2 else 'FAILED'}")

    # counterexample from the PR review: diff([NaN], [1]) must not look clean, and a zero reference
    # must be judged by absolute difference instead of being dropped.
    d_nan = diff(torch.tensor([float("nan"), 1.0]), torch.tensor([1.0, 1.0]))
    d_zero_ok = diff(torch.zeros(4), torch.zeros(4))
    d_zero_bad = diff(torch.ones(4), torch.zeros(4))
    ok3 = (d_nan["nonfinite"] == 1 and d_nan["dev_nonfinite"] == 1 and d_nan["l2_rel"] is None
           and d_zero_ok["zero_ref"] and not d_zero_ok["zero_ref_mismatch"]
           and d_zero_bad["zero_ref_mismatch"] and d_zero_bad["l2_rel"] is None)
    print(f"selftest: NaN/zero-ref counterexamples: device NaN nonfinite {d_nan['nonfinite']} l2_rel {d_nan['l2_rel']}; "
          f"zero-ref clean mismatch {d_zero_ok['zero_ref_mismatch']}; zero-ref dirty mismatch {d_zero_bad['zero_ref_mismatch']} -> {'OK' if ok3 else 'FAILED'}")
    return 0 if ok and ok2 and ok3 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default=None, choices=["capture", "replay"])
    ap.add_argument("--label", default="native"); ap.add_argument("--out", default=None)
    ap.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    ap.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--capture", default=None)
    ap.add_argument("--compact", action="store_true", help="drop per-tensor rows so the verdict file is small enough to commit")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.mode is None or a.out is None:
        ap.error("mode and --out are required")
    return capture(a) if a.mode == "capture" else replay(a)


if __name__ == "__main__":
    raise SystemExit(main())

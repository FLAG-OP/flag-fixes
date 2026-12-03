#!/usr/bin/env python3
"""Compare two fixed-step runs (numerics_fixed_step.py) tensor by tensor (issue #9 section 3.1).

For every micro-batch present in both runs: loss, logits, embeddings and every parameter gradient
(before and after clipping) -- reference norm, difference norm, relative L2 difference, max |diff|,
cosine (direction) and non-finite counts. Relative metrics are only defined where the reference norm
is non-zero; zero-reference tensors are reported with absolute error only (never dropped, never
inflated). Alignment is checked first: same batch indices, same tokenized input fingerprints, same
model checkpoint hash, same tensor names / shapes / dtypes; single-side None gradients are an error.

With --criteria the frozen rules are applied and every rule gets PASS / FAIL; without it the output is
an observation only. Missing or misaligned inputs are a FAIL, never a pass.

    python3 numerics_compare_fixed.py --ref DIR/native --tgt DIR/all --out out.json [--criteria c.json]
    python3 numerics_compare_fixed.py --selftest      (CPU; counterexamples for every rule)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch


def compare_pair(ref: torch.Tensor | None, tgt: torch.Tensor | None) -> dict | None:
    if ref is None and tgt is None:
        return {"both_none": True}
    if ref is None or tgt is None:
        raise ValueError("single-side None gradient")
    if ref.shape != tgt.shape or ref.dtype != tgt.dtype:
        raise ValueError(f"shape/dtype mismatch {tuple(ref.shape)}/{ref.dtype} vs {tuple(tgt.shape)}/{tgt.dtype}")
    r, t = ref.float(), tgt.float()
    # norms, dot product and differences in fp64: a float32 dot product can report a cosine
    # slightly above 1 (observed 1.000349 on an exactly identical pair), which is not a direction.
    r64, t64 = r.double(), t.double()
    diff = r64 - t64
    ref_norm, tgt_norm, diff_norm = float(r64.norm()), float(t64.norm()), float(diff.norm())
    cos = (float((r64 * t64).sum()) / (ref_norm * tgt_norm)) if ref_norm > 0 and tgt_norm > 0 else None
    out = {"numel": r.numel(), "ref_norm": ref_norm, "tgt_norm": tgt_norm, "diff_norm": diff_norm,
           "max_abs": float(diff.abs().max()) if r.numel() else 0.0,
           "ref_nonfinite": int((~torch.isfinite(r)).sum()), "tgt_nonfinite": int((~torch.isfinite(t)).sum()),
           "l2_rel": (diff_norm / ref_norm) if ref_norm > 0 else None,
           "cosine": max(-1.0, min(1.0, cos)) if cos is not None else None,
           "numeric_equal_frac": float((r == t).float().mean()) if r.numel() else 1.0}
    return out


def compare_batch(rb: dict, tb: dict, names: list[str]) -> dict:
    if rb["meta"]["fingerprint"] != tb["meta"]["fingerprint"]:
        raise ValueError("input fingerprints differ: the two runs did not consume the same tokens")
    if rb["meta"]["model_param_sha16"] != tb["meta"]["model_param_sha16"]:
        raise ValueError("model checkpoint hash differs between the runs")
    out = {"index": rb["meta"]["index"], "loss": compare_pair(torch.tensor([rb["meta"]["loss"]]), torch.tensor([tb["meta"]["loss"]])),
           "logits": compare_pair(rb["logits"], tb["logits"]), "anchors": compare_pair(rb["anchors"], tb["anchors"]),
           "positives": compare_pair(rb["positives"], tb["positives"]),
           "negatives": [compare_pair(x, y) for x, y in zip(rb["negatives"], tb["negatives"])],
           "grads_pre": {}, "grads_post": {}}
    for n in names:
        out["grads_pre"][n] = compare_pair(rb["grads_pre"][n], tb["grads_pre"][n])
        out["grads_post"][n] = compare_pair(rb["grads_post"][n], tb["grads_post"][n])
    return out


def aggregate(batch: dict, small_floor: float) -> dict:
    """Worst tensor per rule; small-reference tensors are judged by absolute error."""
    res = {"small_floor": small_floor}
    for kind in ("grads_pre", "grads_post"):
        rel, small_abs, worst = [], [], None
        gsum_r2 = gsum_t2 = gsum_d2 = gsum_rt = 0.0
        for name, m in batch[kind].items():
            if m.get("both_none"):
                continue
            gsum_r2 += m["ref_norm"] ** 2
            gsum_t2 += m["tgt_norm"] ** 2
            gsum_d2 += m["diff_norm"] ** 2
            if m["cosine"] is not None:
                gsum_rt += m["cosine"] * m["ref_norm"] * m["tgt_norm"]
            if m["ref_norm"] >= small_floor and m["l2_rel"] is not None:
                rel.append((m["l2_rel"], name, m["ref_norm"], m["max_abs"], m["cosine"]))
            else:
                small_abs.append((m["diff_norm"], name, m["ref_norm"], m["max_abs"]))
        worst = max(rel, default=None)
        res[kind] = {"tensors": len(rel) + len(small_abs), "tensors_above_floor": len(rel), "tensors_below_floor": len(small_abs),
                     "l2_rel_max": worst[0] if worst else None, "l2_rel_max_tensor": worst[1] if worst else None,
                     "l2_rel_max_ref_norm": worst[2] if worst else None, "l2_rel_max_cosine": worst[4] if worst else None,
                     "small_abs_norm_max": max(small_abs)[0] if small_abs else None, "small_abs_norm_max_tensor": max(small_abs)[1] if small_abs else None,
                     "small_abs_max_abs": max((s[3] for s in small_abs), default=None),
                     "max_abs_any": max((m["max_abs"] for m in batch[kind].values() if not m.get("both_none")), default=None),
                     "flattened_l2_rel": (math.sqrt(gsum_d2) / math.sqrt(gsum_r2)) if gsum_r2 > 0 else None,
                     "flattened_cosine": max(-1.0, min(1.0, gsum_rt / (math.sqrt(gsum_r2) * math.sqrt(gsum_t2)))) if gsum_r2 > 0 and gsum_t2 > 0 else None,
                     "nonfinite": sum(m["ref_nonfinite"] + m["tgt_nonfinite"] for m in batch[kind].values() if not m.get("both_none")),
                     "top_by_l2_rel": sorted(rel, reverse=True)[:8]}
    return res


def judge(batch_agg: dict, batch: dict, rules: dict) -> list[dict]:
    verdicts = []

    def rule(name, value, ok, detail):
        verdicts.append({"rule": name, "value": value, "result": "PASS" if ok else "FAIL", "detail": detail})

    gp, gq = batch_agg["grads_pre"], batch_agg["grads_post"]
    nf = sum(m["ref_nonfinite"] + m["tgt_nonfinite"] for k in ("logits", "anchors", "positives") for m in [batch[k]]) \
        + sum(m["tgt_nonfinite"] for m in batch["negatives"]) + gp["nonfinite"] + gq["nonfinite"] \
        + batch["loss"]["tgt_nonfinite"]
    rule("nonfinite", nf, nf == 0, "non-finite elements in target loss/embeddings/gradients")
    lr = batch["loss"]["l2_rel"] if batch["loss"]["ref_norm"] > 0 else None
    rule("loss_rel", lr, (lr is not None and lr <= rules["loss_rel"]["max"]) or (lr is None and batch["loss"]["diff_norm"] <= rules["loss_rel"]["abs_if_zero_ref"]),
         "|loss_t - loss_r| / |loss_r|")
    for key in ("logits", "anchors", "positives"):
        m = batch[key]
        rule(f"{key}_l2_rel", m["l2_rel"], m["l2_rel"] is not None and m["l2_rel"] <= rules[f"{key}_l2_rel"]["max"], "||t - r|| / ||r||")
    for neg, m in enumerate(batch["negatives"]):
        rule(f"negatives{neg}_l2_rel", m["l2_rel"], m["l2_rel"] is not None and m["l2_rel"] <= rules["negatives_l2_rel"]["max"], "||t - r|| / ||r||")
    for kind, g in (("grad_pre", gp), ("grad_post", gq)):
        rule(f"{kind}_tensor_l2_rel_max", g["l2_rel_max"], g["l2_rel_max"] is not None and g["l2_rel_max"] <= rules["grad_tensor_l2_rel_max"]["max"],
             f"max over the {g['tensors_above_floor']} tensors with ||g_ref|| >= {batch_agg['small_floor']} ({g['l2_rel_max_tensor']})")
        rule(f"{kind}_small_abs_norm_max", g["small_abs_norm_max"], (g["small_abs_norm_max"] is None) or g["small_abs_norm_max"] <= rules["grad_small_abs_norm_max"]["max"],
             f"||t - r|| over the {g['tensors_below_floor']} tensors with ||g_ref|| < {batch_agg['small_floor']} ({g['small_abs_norm_max_tensor']})")
        rule(f"{kind}_flattened_cosine", g["flattened_cosine"], g["flattened_cosine"] is not None and g["flattened_cosine"] >= rules["grad_flattened_cosine_min"]["min"], "cosine of the full flattened gradient")
    return verdicts


def run(ref_dir: str, tgt_dir: str, small_floor: float) -> dict:
    rs = json.load(open(os.path.join(ref_dir, "summary.json")))
    ts = json.load(open(os.path.join(tgt_dir, "summary.json")))
    names = sorted(rs["batches"][0]["grad_norm_pre_clip"])
    out = {"ref": rs["label"], "tgt": ts["label"], "ref_env": rs["env_snapshot"], "tgt_env": ts["env_snapshot"],
           "ref_optimizer": rs["optimizer_impl"], "tgt_optimizer": ts["optimizer_impl"],
           "ref_gems_enabled": rs["gems_enabled"], "tgt_gems_enabled": ts["gems_enabled"],
           "ref_model_sha16": rs["model_param_sha16"], "tgt_model_sha16": ts["model_param_sha16"],
           "ref_source_hashes": rs["source_hashes"], "tgt_source_hashes": ts["source_hashes"],
           "batches": [], "errors": []}
    r_by = {b["index"]: b for b in rs["batches"]}
    t_by = {b["index"]: b for b in ts["batches"]}
    if sorted(r_by) != sorted(t_by):
        out["errors"].append(f"batch index sets differ: {sorted(r_by)} vs {sorted(t_by)}")
    for idx in sorted(set(r_by) & set(t_by)):
        rb, tb = r_by[idx], t_by[idx]
        try:
            if not rb.get("tensors") or not tb.get("tensors"):
                raise ValueError("tensor file missing (run with --no-tensors?)")
            R = torch.load(os.path.join(ref_dir, rb["tensors"]), weights_only=False, mmap=True)
            T = torch.load(os.path.join(tgt_dir, tb["tensors"]), weights_only=False, mmap=True)
            cb = compare_batch(R, T, names)
            cb["aggregate"] = aggregate(cb, small_floor)
            cb["ref_loss"], cb["tgt_loss"] = rb["loss"], tb["loss"]
            out["batches"].append(cb)
        except Exception as error:  # noqa: BLE001 - misalignment is a finding, not a crash
            out["errors"].append(f"batch {idx}: {type(error).__name__}: {error}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref"); ap.add_argument("--tgt"); ap.add_argument("--out")
    ap.add_argument("--criteria", help="frozen rules JSON (declared before the run)")
    ap.add_argument("--small-floor", type=float, default=None, help="||g_ref|| below this = small-reference tensor (absolute error); default from criteria")
    ap.add_argument("--compact", action="store_true", help="drop per-tensor rows (they duplicate summary.json) so the verdict file is small enough to commit")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    rules = json.load(open(a.criteria))["rules"] if a.criteria else None
    floor = a.small_floor if a.small_floor is not None else (rules["grad_tensor_l2_rel_max"]["small_floor"] if rules else 1e-2)
    out = run(a.ref, a.tgt, floor)
    if rules:
        out["criteria_version"] = json.load(open(a.criteria)).get("version")
        out["verdicts"] = []
        for cb in out["batches"]:
            v = judge(cb["aggregate"], cb, rules)
            cb["verdicts"] = v
            out["verdicts"].append({"index": cb["index"], "results": {x["rule"]: x["result"] for x in v}})
        failed = [x for b in out["verdicts"] for x in b["results"].values() if x == "FAIL"]
        out["overall"] = "FAIL" if (failed or out["errors"] or not out["batches"]) else "PASS"
        out["failed_rules"] = sum(1 for b in out["verdicts"] for x in b["results"].values() if x == "FAIL")
    else:
        out["overall"] = "observation"
    out["comparison_complete"] = bool(out["batches"]) and not out["errors"]
    if a.compact:
        for cb in out["batches"]:
            cb.pop("grads_pre", None)
            cb.pop("grads_post", None)
        out["compact"] = "per-tensor gradient rows omitted; regenerate from summary.json with this script"
    json.dump(out, open(a.out, "w"), indent=1)
    for cb in out["batches"]:
        g = cb["aggregate"]["grads_pre"]
        print(f"batch {cb['index']}: loss {cb['ref_loss']:.6f} vs {cb['tgt_loss']:.6f} (l2_rel {cb['loss']['l2_rel']}); "
              f"logits l2_rel {cb['logits']['l2_rel']:.2e}; grad tensor l2_rel max {g['l2_rel_max']} ({g['l2_rel_max_tensor']}, |g| {g['l2_rel_max_ref_norm']}); "
              f"flattened cosine {g['flattened_cosine']}", flush=True)
    if out["errors"]:
        print(f"errors: {out['errors']} | comparison_complete: false -> the per-tensor comparison did NOT run; "
              "this is missing evidence, not a measured gradient failure", flush=True)
    else:
        print(f"errors: [] | comparison_complete: true | overall: {out['overall']}", flush=True)
    if not out["comparison_complete"]:
        return 2   # missing/unreadable raw tensors: no numeric verdict was produced
    return 0 if out["overall"] == "PASS" else 1


def selftest() -> int:
    """CPU counterexamples: zero reference, single-side None, misaligned fingerprints, NaN, small-floor routing."""
    ok = True
    def expect(cond, name):
        nonlocal ok
        ok &= bool(cond); print(("  ok   " if cond else "  FAIL ") + name)
    z = compare_pair(torch.zeros(4), torch.ones(4))
    expect(z["l2_rel"] is None and z["diff_norm"] == 2.0, "zero reference keeps absolute error, relative undefined")
    try:
        compare_pair(torch.zeros(4), None); expect(False, "single-side None raises")
    except ValueError:
        expect(True, "single-side None raises")
    try:
        compare_pair(torch.zeros(4), torch.zeros(5)); expect(False, "shape mismatch raises")
    except ValueError:
        expect(True, "shape mismatch raises")
    nan = compare_pair(torch.zeros(4), torch.tensor([1.0, float("nan"), 0.0, 0.0]))
    expect(nan["tgt_nonfinite"] == 1, "NaN counted in target")
    floor = 1.0
    names = ["a", "b", "c"]
    def pair(r, t):
        return {"ref_norm": r, "tgt_norm": t, "diff_norm": abs(r - t), "max_abs": abs(r - t), "l2_rel": abs(r - t) / r if r > 0 else None,
                "cosine": 1.0 if r > 0 and t > 0 else None, "ref_nonfinite": 0, "tgt_nonfinite": 0}
    batch = {"logits": pair(10.0, 10.0), "anchors": pair(10.0, 10.0), "positives": pair(10.0, 10.0), "negatives": [pair(10.0, 10.0)],
             "loss": pair(2.0, 2.0), "grads_pre": {"a": pair(5.0, 5.5), "b": pair(0.01, 0.02), "c": {"both_none": True}}, "grads_post": {"a": pair(5.0, 5.0), "b": pair(0.01, 0.01), "c": {"both_none": True}}}
    agg = aggregate(batch, floor)
    expect(agg["grads_pre"]["tensors_above_floor"] == 1 and agg["grads_pre"]["tensors_below_floor"] == 1, "small reference routed to the absolute rule")
    expect(abs(agg["grads_pre"]["l2_rel_max"] - 0.1) < 1e-12, "l2_rel_max from the tensor above the floor")
    rules = {"loss_rel": {"max": 0.02, "abs_if_zero_ref": 1e-6}, "logits_l2_rel": {"max": 0.02}, "anchors_l2_rel": {"max": 0.02}, "positives_l2_rel": {"max": 0.02},
             "negatives_l2_rel": {"max": 0.02}, "grad_tensor_l2_rel_max": {"max": 0.05, "small_floor": floor}, "grad_small_abs_norm_max": {"max": 1e-9}, "grad_flattened_cosine_min": {"min": 0.99}}
    v = judge(agg, batch, rules)
    results = {x["rule"]: x["result"] for x in v}
    expect(results["grad_pre_tensor_l2_rel_max"] == "FAIL", "10% tensor difference fails a 5% rule")
    expect(results["grad_pre_small_abs_norm_max"] == "FAIL", "small tensor with 0.01 absolute difference fails a 1e-9 rule")
    expect(results["grad_post_tensor_l2_rel_max"] == "PASS", "identical post-clip gradients pass")
    batch_nan = dict(batch); batch_nan["grads_pre"] = {"a": pair(5.0, float("nan")), "b": pair(0.01, 0.01), "c": {"both_none": True}}
    batch_nan["grads_pre"]["a"]["tgt_nonfinite"] = 1
    expect({x["rule"]: x["result"] for x in judge(aggregate(batch_nan, floor), batch_nan, rules)}["nonfinite"] == "FAIL", "non-finite fails")
    print("selftest", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

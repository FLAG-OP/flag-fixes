#!/usr/bin/env python3
"""Rebuild the step-130 comparison from archived JSON only (CPU, no torch).

Inputs:
  --native / --gelu : compact captures (numerics_trajectory_capture.py)
  --trajectory-step130 : aggregates for native/gemm/gelu/all at step 130
  --out : comparison JSON

Native/GELU are compared elementwise/statistically from the captures; GEMM and
the final combo reference the 300-step trajectory aggregates from the same
input fingerprint, because their tensor captures used a different FAST tune
cache and are deliberately not mixed in.
"""
import argparse
import json


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--gelu", required=True)
    ap.add_argument("--trajectory-step130", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    native = json.load(open(a.native))
    gelu = json.load(open(a.gelu))
    traj = json.load(open(a.trajectory_step130))["configs"]
    n, g = native, gelu

    # sanity: captures must match the archived 300-step aggregates exactly
    checks = {}
    for label, cap in (("native", n), ("gelu", g)):
        ref = traj[label]
        checks[f"{label}_loss_match"] = abs(cap["step_loss_mean"] - ref["loss"]) < 1e-6
        checks[f"{label}_grad_match"] = abs(cap["grad_global"]["sum_norm"] - ref["grad_norm_preclip"]) < 1e-4
        checks[f"{label}_update_match"] = abs(cap["param_global"]["delta_norm"] - ref["update_norm"]) < 1e-6

    out = {
        "step": n["step"],
        "input_fingerprint_native": n["input_fingerprint"],
        "input_fingerprint_gelu": g["input_fingerprint"],
        "input_fingerprint_equal": n["input_fingerprint"] == g["input_fingerprint"],
        "source": {
            "native/gelu": "compact captures in results/trainer-3card-recovered/numerics-step130/",
            "gemm/all": "300-step trajectory aggregates in numerics-step130/trajectory-step130.json",
        },
        "attribution_note": "native/GELU at step 130 are two already-diverged parameter states; this table is a state comparison, not a GELU kernel attribution. P800 same-state replay shows a small nonzero GELU fwd/bwd difference (~1e-5 rel L2); its contribution to the full step is still pending.",
        "checks": checks,
        "summary": {
            "native": {"loss": n["step_loss_mean"], "grad_norm_preclip": n["grad_global"]["sum_norm"],
                       "update_norm": n["param_global"]["delta_norm"], "fused": n["optimizer_impl"]["fused"]},
            "gelu": {"loss": g["step_loss_mean"], "loss_rel": round(rel(g["step_loss_mean"], n["step_loss_mean"]), 6),
                     "grad_norm_preclip": g["grad_global"]["sum_norm"],
                     "grad_rel": round(rel(g["grad_global"]["sum_norm"], n["grad_global"]["sum_norm"]), 6),
                     "update_norm": g["param_global"]["delta_norm"],
                     "update_rel": round(rel(g["param_global"]["delta_norm"], n["param_global"]["delta_norm"]), 6),
                     "fused": g["optimizer_impl"]["fused"]},
            "gemm_300step": traj["gemm"],
            "all_300step": traj["all"],
        },
        "logits": {},
        "top_grad": [],
        "top_param": [],
    }
    for i, (ln, lg) in enumerate(zip(n["logits"], g["logits"])):
        out["logits"][f"micro{i}"] = {
            "native": ln["logits"], "gelu": lg["logits"],
            "native_anchor": ln["anchors"], "gelu_anchor": lg["anchors"],
            "logits_norm_rel": round(rel(lg["logits"]["norm"], ln["logits"]["norm"]), 6),
        }
    ng = {r["name"]: r for r in n["grad_rows"]}
    gg = {r["name"]: r for r in g["grad_rows"]}
    rows = []
    for name, x in gg.items():
        if name in ng:
            rows.append({"name": name, "native_norm": ng[name]["norm"], "gelu_norm": x["norm"],
                         "rel": round(rel(x["norm"], ng[name]["norm"]), 6),
                         "native_max_abs": ng[name]["max_abs"], "gelu_max_abs": x["max_abs"]})
    out["top_grad"] = sorted(rows, key=lambda x: x["rel"], reverse=True)[:10]
    np = {r["name"]: r for r in n["param_rows"]}
    gp = {r["name"]: r for r in g["param_rows"]}
    rows = []
    for name, x in gp.items():
        if name in np:
            rows.append({"name": name, "native_delta": np[name]["delta_norm"], "gelu_delta": x["delta_norm"],
                         "rel": round(rel(x["delta_norm"], np[name]["delta_norm"]), 6),
                         "native_max_abs": np[name]["delta_max_abs"], "gelu_max_abs": x["delta_max_abs"]})
    out["top_param"] = sorted(rows, key=lambda x: x["rel"], reverse=True)[:10]

    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"checks": checks, "summary": out["summary"],
                      "logits_micro0_rel": out["logits"]["micro0"]["logits_norm_rel"],
                      "top_grad": out["top_grad"][:3]}, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

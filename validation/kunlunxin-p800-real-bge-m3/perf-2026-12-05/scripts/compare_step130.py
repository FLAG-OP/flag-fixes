#!/usr/bin/env python3
"""Compare step-130 compact captures: native / GELU / FAST GEMM / combo."""
import json
import sys


def load(path):
    return json.load(open(path))


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def main():
    paths = {
        "native": sys.argv[1],
        "gemm": sys.argv[2],
        "gelu": sys.argv[3],
        "all": sys.argv[4],
        "out": sys.argv[5],
    }
    D = {k: load(v) for k, v in paths.items() if k != "out"}
    native = D["native"]
    fps = {k: v.get("input_fingerprint") for k, v in D.items()}
    if len(set(fps.values())) != 1:
        print("INPUT FINGERPRINT MISMATCH", fps)
        return 2
    out = {
        "step": native["step"],
        "input_fingerprint": native["input_fingerprint"],
        "optimizer": {k: v.get("optimizer_impl") for k, v in D.items()},
        "summary": {},
        "logits": {},
        "top_grad_outliers": {},
        "top_param_outliers": {},
    }
    for k, v in D.items():
        out["summary"][k] = {
            "loss": v["step_loss_mean"],
            "loss_abs": round(abs(v["step_loss_mean"] - native["step_loss_mean"]), 6),
            "loss_rel": round(rel(v["step_loss_mean"], native["step_loss_mean"]), 6),
            "grad_norm": v["grad_global"]["sum_norm"],
            "grad_rel": round(rel(v["grad_global"]["sum_norm"], native["grad_global"]["sum_norm"]), 6),
            "update_norm": v["param_global"]["delta_norm"],
            "update_rel": round(rel(v["param_global"]["delta_norm"], native["param_global"]["delta_norm"]), 6),
            "fused": v["optimizer_impl"]["fused"],
        }
        # logits stats per micro-batch
        out["logits"][k] = [
            {"loss": None, "logits_norm": x["logits"]["norm"], "logits_mean": x["logits"]["mean"],
             "logits_std": x["logits"]["std"], "logits_max_abs": x["logits"]["max_abs"],
             "anchor_norm": x["anchor_embedding"]["norm"], "logits_sha16": x["logits"]["sha16"]}
            for x in v["logits"]
        ]
        if k == "native":
            continue
        grad = {r["name"]: r for r in v["grad_rows"]}
        ngrad = {r["name"]: r for r in native["grad_rows"]}
        rows = []
        for name, r in grad.items():
            if name in ngrad:
                rows.append({"name": name, "grad_norm": r["norm"],
                             "native_grad_norm": ngrad[name]["norm"],
                             "grad_rel": round(rel(r["norm"], ngrad[name]["norm"]), 6),
                             "grad_max_abs": r["max_abs"],
                             "native_grad_max_abs": ngrad[name]["max_abs"]})
        out["top_grad_outliers"][k] = sorted(rows, key=lambda x: x["grad_rel"], reverse=True)[:10]
        param = {r["name"]: r for r in v["param_rows"]}
        nparam = {r["name"]: r for r in native["param_rows"]}
        rows = []
        for name, r in param.items():
            if name in nparam:
                rows.append({"name": name, "delta_norm": r["delta_norm"],
                             "native_delta_norm": nparam[name]["delta_norm"],
                             "delta_rel": round(rel(r["delta_norm"], nparam[name]["delta_norm"]), 6),
                             "delta_max_abs": r["delta_max_abs"],
                             "native_delta_max_abs": nparam[name]["delta_max_abs"]})
        out["top_param_outliers"][k] = sorted(rows, key=lambda x: x["delta_rel"], reverse=True)[:10]
    # logits rel per micro-batch
    out["logits_rel_vs_native"] = {}
    for k in ("gemm", "gelu", "all"):
        out["logits_rel_vs_native"][k] = [
            {"micro": i,
             "logits_norm_rel": round(rel(a["logits_norm"], b["logits_norm"]), 6),
             "logits_max_abs": a["logits_max_abs"],
             "native_logits_max_abs": b["logits_max_abs"]}
            for i, (a, b) in enumerate(zip(out["logits"][k], out["logits"]["native"]))
        ]
    json.dump(out, open(paths["out"], "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))
    print("top GELU grad outliers:", out["top_grad_outliers"]["gelu"][:3])
    print("top GELU param outliers:", out["top_param_outliers"]["gelu"][:3])
    return 0


if __name__ == "__main__":
    sys.exit(main())

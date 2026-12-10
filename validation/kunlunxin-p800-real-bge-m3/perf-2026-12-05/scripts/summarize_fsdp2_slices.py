#!/usr/bin/env python3
"""Rebuild 3-card fixed-slice precision stats from six rank JSON files (CPU)."""
import argparse
import json
import math
import statistics


def rel_l2(diff, ref):
    dn = math.sqrt(sum(x * x for x in ref))
    dd = math.sqrt(sum(x * x for x in diff))
    return dd / dn if dn > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-dir", required=True)
    ap.add_argument("--combo-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    N = {r: json.load(open(f"{a.native_dir}/rank{r}.json")) for r in range(3)}
    C = {r: json.load(open(f"{a.combo_dir}/rank{r}.json")) for r in range(3)}
    out = {
        "mapping": {"0": 6, "1": 3, "2": 2},
        "sampling": "pre-clip gradient; post-step parameter delta; first 256 elements of each same-name local shard",
        "input_fingerprint_equal": all(N[r]["input_fingerprint"] == C[r]["input_fingerprint"] for r in range(3)),
        "per_rank": {},
        "source": {"native_dir": a.native_dir, "combo_dir": a.combo_dir},
    }
    for r in range(3):
        n, c = N[r], C[r]
        rec = {
            "input_fingerprint": n["input_fingerprint"],
            "input_fingerprint_equal": n["input_fingerprint"] == c["input_fingerprint"],
            "loss_rel": round(abs(c["step_loss_mean"] - n["step_loss_mean"]) / max(abs(n["step_loss_mean"]), 1e-12), 6),
            "loss_rel_pct": round(abs(c["step_loss_mean"] - n["step_loss_mean"]) / max(abs(n["step_loss_mean"]), 1e-12) * 100, 4),
            "grad_norm_rel_preclip": round(abs(c["grad_global"]["sum_norm"] - n["grad_global"]["sum_norm"]) / max(abs(n["grad_global"]["sum_norm"]), 1e-12), 6),
            "update_norm_rel": round(abs(c["param_global"]["delta_norm"] - n["param_global"]["delta_norm"]) / max(abs(n["param_global"]["delta_norm"]), 1e-12), 6),
            "optimizer_fused": c["optimizer_impl"]["fused"],
        }
        for kind, key in (("grad_preclip", "grad_rows"), ("param_delta", "param_rows")):
            ng = {x["name"]: x for x in n[key]}
            cg = {x["name"]: x for x in c[key]}
            rows, nv, cv = [], [], []
            for name, x in cg.items():
                y = ng.get(name)
                if not y or not x.get("slice") or not y.get("slice"):
                    continue
                m = min(len(x["slice"]), len(y["slice"]))
                d = [x["slice"][i] - y["slice"][i] for i in range(m)]
                rows.append({"name": name, "rel_l2_slice": round(rel_l2(d, y["slice"][:m]), 6),
                             "max_abs_slice": round(max(abs(v) for v in d), 8), "slice_len": m})
                nv.extend(y["slice"][:m]); cv.extend(x["slice"][:m])
            vals = [z["rel_l2_slice"] for z in rows]
            diff = [a - b for a, b in zip(nv, cv)]
            rec[kind] = {
                "tensor_count": len(rows),
                "rel_l2_slice_max": max(vals) if vals else None,
                "rel_l2_slice_median": round(statistics.median(vals), 6) if vals else None,
                "global_slice_rel_l2": round(rel_l2(diff, nv), 6) if nv else None,
                "global_slice_max_abs": round(max(abs(v) for v in diff), 8) if diff else None,
                "top_tensors": sorted(rows, key=lambda z: z["rel_l2_slice"], reverse=True)[:10],
            }
        out["per_rank"][f"rank{r}"] = rec
    out["note"] = ("grad_preclip is sampled before clip; post-clip gradient norm-magnitude relative difference is "
                   "recorded separately in fsdp2_same_input_compare.json (0.38%/0.25%/0.42%). Fixed-slice relative "
                   "L2 is sensitive to near-zero bias slices; max_abs and global norms are reported alongside.")
    json.dump(out, open(a.out, "w"), indent=1)
    for r, v in out["per_rank"].items():
        print(r, "loss%", v["loss_rel_pct"], "grad", v["grad_preclip"]["rel_l2_slice_max"],
              v["grad_preclip"]["rel_l2_slice_median"], "param", v["param_delta"]["rel_l2_slice_max"],
              v["param_delta"]["rel_l2_slice_median"], "fused", v["optimizer_fused"])
    print("saved", a.out)


if __name__ == "__main__":
    main()

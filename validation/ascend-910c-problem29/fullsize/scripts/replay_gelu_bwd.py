"""Replay layer-23 GELU backward from the REAL training capture
(capture_gelu_bwd.py): compare ACLNN / FlagGems / FP64 dx per captured call.

Round-22 review fixes vs commit 1058ccc3:
  - compare mode is pure CPU (no NPU allocation at all);
  - BF16 outputs are compared BY BIT PATTERN (uint16 view), not by values
    rounded to 9 decimals (which reported 0.0 for a real 1.46e-11 max diff);
  - JSON keeps raw float precision, display uses scientific notation;
  - reports: mismatch count / fraction, first mismatch flat index, max-diff
    flat index + coordinates, and x/dy/dx values at that point (native,
    gems, fp64 reference, bf16-rounded fp64 reference);
  - keeps the FP64 mathematical reference AND the bf16-rounded comparison,
    and records the actual gelu approximate mode used.

Usage:
  native: python3 replay_gelu_bwd.py --mode native --data results/gelu_bwd_replay_data.pt --out results/gelu_bwd_dx_native.pt
  gems:   PYTHONPATH=<tree>/src python3 replay_gelu_bwd.py --mode gems --data results/gelu_bwd_replay_data.pt --out results/gelu_bwd_dx_<tree>.pt
  compare (pure CPU): python3 replay_gelu_bwd.py --mode compare --data results/gelu_bwd_replay_data.pt \
                        --native results/gelu_bwd_dx_native.pt --gems results/gelu_bwd_dx_cand.pt \
                        --gems-label gems_cand --out results/gelu_bwd_compare.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["native", "gems", "compare"])
ap.add_argument("--data", default="results/gelu_bwd_replay_data.pt")
ap.add_argument("--out", default="")
ap.add_argument("--native", default="", help="compare: native dx pt from --mode native")
ap.add_argument("--gems", default="", help="compare: gems dx pt from --mode gems")
ap.add_argument("--gems-label", default="gems", help="compare: label for the gems side")
ap.add_argument("--capture-config", default="",
                choices=["", "native", "gems_bwd_only"],
                help="compare: which implementation produced the in-situ dx in --data "
                     "(explicit source for capture data saved before the config field "
                     "was added; newer capture files carry it inside)")
args = ap.parse_args()

if args.mode == "compare":
    # PURE CPU — never touch the NPU in this mode (review fix)
    cap = torch.load(args.data, map_location="cpu", weights_only=False)
    capture_config = args.capture_config or cap.get("config")
    if not capture_config:
        raise SystemExit("--capture-config required: capture data has no embedded config")
    nd = torch.load(args.native, map_location="cpu", weights_only=False)
    gd = torch.load(args.gems, map_location="cpu", weights_only=False)

    def bf16_bits(t):
        return t.contiguous().view(torch.uint16) if t.dtype == torch.bfloat16 else None

    report = {
        "approximate_mode": "none (erf-based; nn.GELU() default, aten gelu_backward approximate='none')",
        "capture_micro": cap.get("micro"),
        "capture_config": capture_config,
        "gems_label": args.gems_label,
        "per_call": [], "aggregate": {},
    }
    agg = {"numel": 0, "insitu_vs_native_mism": 0, "insitu_vs_gems_mism": 0,
           "native_vs_gems_mism": 0}
    for i, rec in enumerate(cap["records"]):
        x, dy = rec["x"], rec["dy"]
        dx_n = nd["records"][i]["dx"]
        dx_g = gd["records"][i]["dx"]
        dx_s = rec["dx"]  # in-situ dx captured during the real training run
        assert x.dtype == dy.dtype == dx_n.dtype == dx_g.dtype == dx_s.dtype == torch.bfloat16

        # FP64 mathematical reference (erf-based gelu_backward, approximate='none')
        SQRT2 = math.sqrt(2.0)
        INVSQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
        x64, dy64 = x.double(), dy.double()
        dx_ref = dy64 * (0.5 * (1.0 + torch.erf(x64 / SQRT2)) + x64 * torch.exp(-0.5 * x64 * x64) * INVSQRT2PI)
        dx_ref_bf16 = dx_ref.to(torch.bfloat16)  # bf16-rounded comparison

        d = (dx_g.double() - dx_n.double()).abs()
        max_flat = int(d.view(-1).argmax())
        max_abs = float(d.view(-1)[max_flat])
        rel_l2 = float((dx_g.double() - dx_n.double()).norm() / dx_n.double().norm().clamp_min(1e-30))
        bits_n, bits_g, bits_s = bf16_bits(dx_n), bf16_bits(dx_g), bf16_bits(dx_s)
        mismatch_mask = bits_n != bits_g
        mism = int(mismatch_mask.sum())
        first_flat = int(mismatch_mask.view(-1).nonzero()[0]) if mism else None
        # replay verification, BOTH directions (round-24 review fix): the
        # in-situ dx must be compared against the replay of ITS OWN
        # implementation, not always against the gems replay
        insitu_vs_native_mism = int((bits_s != bits_n).sum())
        insitu_vs_gems_mism = int((bits_s != bits_g).sum())
        reproduces = insitu_vs_native_mism == 0 if capture_config == "native" else insitu_vs_gems_mism == 0
        # bf16-rounded fp64 reference vs both implementations
        refb_vs_n = int((bf16_bits(dx_ref_bf16) != bits_n).sum())
        refb_vs_g = int((bf16_bits(dx_ref_bf16) != bits_g).sum())

        def coord(flat):
            B, L, H = x.shape
            return {"b": flat // (L * H), "seq": (flat // H) % L, "h": flat % H}

        entry = {
            "branch": rec["branch"], "shape": rec["x_shape"], "numel": x.numel(),
            "native_vs_gems": {
                "bit_mismatch_count": mism,
                "bit_mismatch_frac": mism / x.numel(),
                "first_mismatch_flat": first_flat,
                "max_abs_diff": max_abs,
                "max_abs_flat": max_flat, "max_abs_coord": coord(max_flat),
                "rel_l2": rel_l2,
            },
            "insitu_vs_replays": {
                "insitu_vs_native_mismatch": insitu_vs_native_mism,
                "insitu_vs_gems_mismatch": insitu_vs_gems_mism,
                "judged_by": capture_config,
                "replay_reproduces_insitu": reproduces,
            },
            "fp64_reference": {
                "native_vs_ref_rel_l2": float((dx_n.double() - dx_ref).norm() / dx_ref.norm().clamp_min(1e-30)),
                "gems_vs_ref_rel_l2": float((dx_g.double() - dx_ref).norm() / dx_ref.norm().clamp_min(1e-30)),
                "bf16round_ref_vs_native_mismatch": refb_vs_n,
                "bf16round_ref_vs_gems_mismatch": refb_vs_g,
            },
            "max_diff_point": {
                "x": x.view(-1)[max_flat].item(), "dy": dy.view(-1)[max_flat].item(),
                "dx_native": dx_n.view(-1)[max_flat].item(), "dx_gems": dx_g.view(-1)[max_flat].item(),
                "dx_fp64_ref": dx_ref.view(-1)[max_flat].item(),
                "dx_fp64_ref_bf16round": dx_ref_bf16.view(-1)[max_flat].item(),
                "dx_insitu": dx_s.view(-1)[max_flat].item(),
            },
        }
        report["per_call"].append(entry)
        agg["numel"] += x.numel()
        agg["insitu_vs_native_mism"] += insitu_vs_native_mism
        agg["insitu_vs_gems_mism"] += insitu_vs_gems_mism
        agg["native_vs_gems_mism"] += mism
    agg_reproduces = (agg["insitu_vs_native_mism"] == 0) if capture_config == "native" \
        else (agg["insitu_vs_gems_mism"] == 0)
    report["aggregate"] = {
        "native_vs_gems_bit_mismatch_count": agg["native_vs_gems_mism"], "numel": agg["numel"],
        "native_vs_gems_bit_mismatch_frac": agg["native_vs_gems_mism"] / agg["numel"],
        "capture_config": capture_config,
        "insitu_vs_native_mismatch": agg["insitu_vs_native_mism"],
        "insitu_vs_gems_mismatch": agg["insitu_vs_gems_mism"],
        "replay_reproduces_insitu": agg_reproduces,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    sys.exit(0)

# ---- replay modes (native / gems): one process per implementation ----
cap = torch.load(args.data, map_location="cpu", weights_only=False)
if args.mode == "gems":
    import flag_gems
    flag_gems.only_enable(include=["gelu_backward"])

import torch_npu  # noqa: E402  (native mode too — ACLNN path)

out_records = []
for rec in cap["records"]:
    x = rec["x"].to("npu", torch.bfloat16)
    dy = rec["dy"].to("npu", torch.bfloat16)
    dx = torch.ops.aten.gelu_backward(dy, x)  # approximate='none' default — matches nn.GELU()
    torch.npu.synchronize()
    out_records.append({"branch": rec["branch"], "dx": dx.cpu().clone()})
torch.save({"mode": args.mode, "records": out_records}, args.out)
print(f"[{args.mode}] wrote {args.out} ({len(out_records)} calls)")

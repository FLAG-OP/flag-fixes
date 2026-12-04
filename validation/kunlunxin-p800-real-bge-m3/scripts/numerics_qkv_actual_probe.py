#!/usr/bin/env python3
"""Replay the real layer-0 Q/K/V modules with the actual hidden input and weights.

capture  Run the native model on batch 23, capture the positive-field input to
         backbone.encoder.layer.0.attention.self.query/key/value and the actual
         module outputs. Save the input, weights, biases and outputs.
run      In a separate native/GEMM process, load that file and replay F.linear
         (and x @ W.T + b) with exactly those tensors. This isolates the module
         arithmetic from the rest of the graph and from checkpoint loading.
compare  Compare the replayed outputs between two run files, and compare each
         against the model's captured output.

    python3 numerics_qkv_actual_probe.py capture --label native --out DIR --batch-index 23
    python3 numerics_qkv_actual_probe.py run --label gemm --capture DIR/native/qkv.pt --out DIR
    python3 numerics_qkv_actual_probe.py compare --ref DIR/native/run.pt --tgt DIR/gemm/run.pt --out DIR/native_vs_gemm.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def first_tensor(value):
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)) and value and torch.is_tensor(value[0]):
        return value[0]
    return None


def capture(a) -> int:
    from bge_numerics_common import batch_fingerprint, build, forward_with_capture, setup
    from flagscale.train.train_retrieval import autocast_context

    dev, platform, gems = setup(a.flagscale_root, "cuda", a.flaggems_include, a.seed)
    B = build(a.conf, dev)
    cfg, model = B["cfg"], B["model"]
    dtype_name = str(cfg.model.get("torch_dtype", "bf16"))
    temperature = float(cfg.temperature)
    stream = iter(B["loaders"][0])
    batch = None
    for _ in range(a.batch_index + 1):
        batch = next(stream)
    fp = batch_fingerprint(model, {k: list(v) for k, v in batch.items()})
    names = ["backbone.encoder.layer.0.attention.self.query",
             "backbone.encoder.layer.0.attention.self.key",
             "backbone.encoder.layer.0.attention.self.value"]
    mods = dict(model.named_modules())
    captures = {n: {"in": [], "out": []} for n in names}

    def pre_hook(name):
        def _hook(_m, inputs):
            t = first_tensor(inputs)
            if t is not None:
                captures[name]["in"].append(t.detach().to("cpu", copy=True))
        return _hook

    def post_hook(name):
        def _hook(_m, _inputs, output):
            t = first_tensor(output)
            if t is not None:
                captures[name]["out"].append(t.detach().to("cpu", copy=True))
        return _hook

    handles = []
    for n in names:
        handles.append(mods[n].register_forward_pre_hook(pre_hook(n)))
        handles.append(mods[n].register_forward_hook(post_hook(n)))
    try:
        torch.manual_seed(a.seed * 1000 + a.batch_index)
        with autocast_context(dev, dtype_name):
            forward_with_capture(model, batch, dev, temperature)
        torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()
    # call 0=anchor, 1=positive, 2..=hard negatives; positive is the long field
    call = 1
    x = captures[names[0]]["in"][call]
    rec = {"label": a.label, "batch_index": a.batch_index, "fingerprint": fp, "call": call,
           "x": x, "weights": {}, "biases": {}, "model_outputs": {}}
    for n in names:
        short = n.rsplit(".", 1)[-1]
        rec["weights"][short] = mods[n].weight.detach().to("cpu", copy=True)
        rec["biases"][short] = mods[n].bias.detach().to("cpu", copy=True)
        rec["model_outputs"][short] = captures[n]["out"][call]
        if not torch.equal(captures[n]["in"][call], x):
            print(f"FAILED: {n} input differs from query input", file=sys.stderr)
            return 2
    os.makedirs(os.path.join(a.out, a.label), exist_ok=True)
    path = os.path.join(a.out, a.label, "qkv.pt")
    torch.save(rec, path)
    print(f"{a.label}: captured batch {a.batch_index} positive call, x {tuple(x.shape)} -> {path}", flush=True)
    return 0


def run(a) -> int:
    from bge_numerics_common import setup
    from flagscale.train.train_retrieval import autocast_context

    dev, platform, gems = setup(a.flagscale_root, "cuda", a.flaggems_include, a.seed)
    rec = torch.load(a.capture, map_location="cpu", weights_only=False, mmap=True)
    x = rec["x"].to(dev)
    out = {"label": a.label, "gems_enabled": bool(gems), "op": {}, "model_outputs": rec["model_outputs"]}
    order = [x.strip() for x in a.order.split(",") if x.strip()]
    for short in order:
        w = rec["weights"][short].to(dev)
        b = rec["biases"][short].to(dev)
        with torch.no_grad(), autocast_context(dev, "bf16"):
            y_linear = torch.nn.functional.linear(x, w, b)
            y_matmul = torch.matmul(x, w.t()) + b
        out["op"][short] = {"linear": y_linear.float().cpu(), "matmul": y_matmul.float().cpu()}
        print(f"{a.label} {short}: linear {tuple(y_linear.shape)}", flush=True)
    os.makedirs(os.path.join(a.out, a.label), exist_ok=True)
    path = os.path.join(a.out, a.label, "run.pt")
    torch.save(out, path)
    print(f"{a.label}: saved {path}", flush=True)
    return 0


def diff(x: torch.Tensor, y: torch.Tensor) -> dict:
    a = x.double().flatten(); b = y.double().flatten()
    d = a - b; nb = float(b.norm())
    return {"l2_rel": float(d.norm()) / nb if nb > 0 else None,
            "max_abs": float(d.abs().max()) if d.numel() else 0.0,
            "nonfinite": int((~torch.isfinite(a)).sum() + (~torch.isfinite(b)).sum())}


def compare(a) -> int:
    ref = torch.load(a.ref, map_location="cpu", weights_only=False, mmap=True)
    tgt = torch.load(a.tgt, map_location="cpu", weights_only=False, mmap=True)
    out = {"ref": ref["label"], "tgt": tgt["label"], "ops": {}}
    for short in ("query", "key", "value"):
        out["ops"][short] = {}
        for kind in ("linear", "matmul"):
            out["ops"][short][kind] = diff(ref["op"][short][kind], tgt["op"][short][kind])
            out["ops"][short][f"{kind}_vs_native_model"] = diff(ref["op"][short][kind], ref["model_outputs"][short])
            out["ops"][short][f"{kind}_vs_target_model"] = diff(tgt["op"][short][kind], tgt["model_outputs"][short])
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{ref['label']} vs {tgt['label']}")
    for short, v in out["ops"].items():
        print(f"  {short}: linear {v['linear']['l2_rel']:.3e} matmul {v['matmul']['l2_rel']:.3e} "
              f"| ref-model {v['linear_vs_native_model']['l2_rel']:.3e} tgt-model {v['linear_vs_target_model']['l2_rel']:.3e}")
    print(f"saved {a.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--label", required=True); c.add_argument("--out", required=True)
    c.add_argument("--batch-index", type=int, default=23)
    c.add_argument("--conf", default="/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml")
    c.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    c.add_argument("--flaggems-include", default=None)
    c.add_argument("--seed", type=int, default=42)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True); r.add_argument("--capture", required=True); r.add_argument("--out", required=True)
    r.add_argument("--flagscale-root", default="/workspace/FlagScale-stock")
    r.add_argument("--flaggems-include", default=None)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--order", default="query,key,value")
    d = sub.add_parser("compare")
    d.add_argument("--ref", required=True); d.add_argument("--tgt", required=True); d.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"capture": capture, "run": run, "compare": compare}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())

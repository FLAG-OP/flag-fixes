"""Ascend 910C problem29 accuracy matrix v7 (issue #4; v6 criteria unchanged,
evidence-completeness fixes from review round 1).

Criteria (identical to ZW810E issue #5 v6): production comparator — per-position
normal gate `rel <= max(4*eps, 1.5*native same-position)`, raw-bit FTZ/±0, fixed
ULP ordinals; separate passed/diff/hard counts; non-zero exit iff hard failures.

v7 changes (PR #25 review, items 3/4):
  - slice/transpose LAYOUTS ARE CONSTRUCTED ON NPU. The previous version built
    them on CPU and moved them over, then used `clone().requires_grad_(True)`
    which CONTIGUIZES (verified: sliced stride (2560,2) -> clone -> (1280,1)),
    so the op never actually saw the strided input. Now every case records
    `input_stride` / `input_is_contiguous` on the device tensor and ASSERTS it
    equals the CPU-reference stride pattern before any call; the grad path uses
    `detach().requires_grad_(True)` (stride-preserving view, verified).
  - gelu_and_mul now records BACKWARD for BOTH inputs: native d/da, d/db;
    enable-path (aten F.gelu(a)*b) d/da, d/db compared per input; the direct
    fused `flag_gems.gelu_and_mul(a, b)` backward attempt is archived with its
    exact error (expected: no autograd formula) plus the native control.
  - same CPU-generated VALUES for every tree run (per-case input sha256), CPU
    fp64 oracle (ascend backend: fp64_enabled=False).

Run: PYTHONPATH=<tree>/src python3 accuracy_matrix.py --out results/accuracy_matrix.json --tree-label baseline
"""
import argparse
import hashlib
import json
import math
import sys
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import comparator as C  # production gate

DTYPE_BITS = {
    "float16": {"max_sub": 0x03FF, "min_norm": 0x0400, "min_sub": 0x0001, "inf": 0x7C00, "nan": 0x7E00},
    "bfloat16": {"max_sub": 0x007F, "min_norm": 0x0080, "min_sub": 0x0001, "inf": 0x7F80, "nan": 0x7FC0},
    "float32": {"max_sub": 0x007FFFFF, "min_norm": 0x00800000, "min_sub": 0x00000001, "inf": 0x7F800000, "nan": 0x7FC00000},
}
DEV = "npu"


def bits_tensor(pairs, dtype):
    vals = []
    for bits, neg in pairs:
        if dtype == "float16":
            u = torch.tensor([bits], dtype=torch.int16).view(torch.float16).item()
        elif dtype == "bfloat16":
            u = torch.tensor([bits], dtype=torch.int16).view(torch.bfloat16).item()
        else:
            u = torch.tensor([bits], dtype=torch.int32).view(torch.float32).item()
        vals.append(-u if neg else u)
    return torch.tensor(vals, dtype=getattr(torch, dtype)).repeat(1, 8)


def boundary_pairs(dtype):
    b = DTYPE_BITS[dtype]
    return [
        (b["max_sub"], False), (b["max_sub"], True),
        (b["min_norm"], False), (b["min_norm"], True),
        (b["min_sub"], False), (b["min_sub"], True),
        (0x0000, False), (0x0000, True),
        (b["inf"], False), (b["inf"], True), (b["nan"], False),
    ]


def make_value_class(cls, shape, dtype):
    """CPU generation for cross-run bitwise VALUE identity; caller moves to NPU."""
    g = torch.Generator(device="cpu").manual_seed(zlib.crc32(cls.encode()))
    dt = getattr(torch, dtype)
    if cls == "empty":
        return torch.empty(*shape, dtype=dt)
    if cls == "boundary":
        t = bits_tensor(boundary_pairs(dtype), dtype)
        flat = t.reshape(1, -1).repeat(1, math.ceil(math.prod(shape) / t.numel()) + 1)
        return flat[:, : math.prod(shape)].reshape(shape)
    if cls == "small":
        return torch.randn(shape, generator=g, dtype=dt) * 0.01
    if cls == "large":
        return torch.randn(shape, generator=g, dtype=dt) * 10
    return torch.randn(shape, generator=g, dtype=dt)


def apply_layout_cpu(x, layout):
    """reference layout ops (stride source of truth)."""
    if layout == "contig":
        return x
    if layout == "transposed":
        return x.clone().t().contiguous().t()
    if layout == "sliced":
        base = torch.cat([x, x], dim=1).contiguous()
        return base[:, ::2]
    raise ValueError(layout)


def apply_layout_npu(x, layout):
    """the SAME layout ops executed on the NPU tensor (review round 1, item 4)."""
    if layout == "contig":
        return x
    if layout == "transposed":
        return x.t().contiguous().t()
    if layout == "sliced":
        base = torch.cat([x, x], dim=1).contiguous()
        return base[:, ::2]
    raise ValueError(layout)


def sha256_tensor(t):
    if t.numel() == 0:
        return "empty"
    return hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def oracle_out(x_cpu, op, b_cpu=None):
    xx = x_cpu.double()
    if op == "gelu_none":
        y = xx * 0.5 * (1.0 + torch.erf(xx / math.sqrt(2.0)))
    elif op == "gelu_tanh":
        u = math.sqrt(2.0 / math.pi) * (xx + 0.044715 * xx**3)
        y = xx * 0.5 * (1.0 + torch.tanh(u))
    else:
        raise ValueError(op)
    if b_cpu is not None:
        y = y * b_cpu.double()
    return y


def oracle_grad(x_cpu, op, b_cpu=None):
    xx = x_cpu.double()
    if op == "gelu_none":
        phi = 0.5 * (1.0 + torch.erf(xx / math.sqrt(2.0)))
        pdf = torch.exp(-0.5 * xx * xx) / math.sqrt(2.0 * math.pi)
        g = phi + xx * pdf
    else:
        u = math.sqrt(2.0 / math.pi) * (xx + 0.044715 * xx**3)
        t = torch.tanh(u)
        du = math.sqrt(2.0 / math.pi) * (1.0 + 3 * 0.044715 * xx * xx)
        g = 0.5 * (1.0 + t) + xx * 0.5 * (1.0 - t * t) * du
    if b_cpu is not None:
        g = g * b_cpu.double()
    return g


CASES = []
# injection selftest target: a case that PASSES on the baseline archive
# (gate violations 0) so the corrupted failure is unambiguous and can be
# distinguished from the naturally-failing cases by check_run (review round 3).
INJECT_CASE = "gelu_none|float32|contig|small"


def build_cases():
    shapes = {"small": (17, 33), "typical": (2048, 1280), "empty": (0, 128), "boundary": (64, 128), "large": (2048, 1280)}
    for op in ("gelu_none", "gelu_tanh", "gelu_and_mul"):
        for dtype in ("float32", "bfloat16", "float16"):
            for layout in ("contig", "transposed", "sliced"):
                for cls in ("typical", "boundary", "small", "large", "empty"):
                    if op == "gelu_and_mul" and cls == "empty":
                        continue
                    CASES.append((f"{op}|{dtype}|{layout}|{cls}", (op, dtype, layout, cls), shapes[cls]))


def out_only_verdict(n_out, g_out, oracle_out, dtype):
    """forward-only gate (grads N/A on both sides)."""
    return C.compare_case(n_out, g_out, None, None, oracle_out, None, dtype)["verdict"]


def grad_only_verdict(n_out, n_grad, g_grad, oracle_out, oracle_grad, dtype):
    """gradient-only gate: forward columns neutralized by passing the SAME
    tensor as native and gems output, so the verdict reflects only the declared
    gradient gate (review round 4: the previous fused_*_verdict was the JOINT
    forward+gradient verdict and the forward misorder leaked into it)."""
    if (n_grad is None) != (g_grad is None):
        return "FAIL"  # presence mismatch
    if n_grad is None:
        return "N/A"
    return C.compare_case(n_out, n_out, n_grad, g_grad, oracle_out, oracle_grad, dtype)["verdict"]


def verdict_worst(*vs):
    if "FAIL" in vs:
        return "FAIL"
    if "DIFF" in vs:
        return "DIFF"
    return "PASS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tree-label", default="baseline")
    ap.add_argument("--inject-fail", action="store_true")
    args = ap.parse_args()

    import flag_gems

    print(
        "accuracy_matrix v7 (ascend): CPU-fp64 oracle, per-position normal gate, "
        "raw-bit FTZ/±0, NPU-constructed layouts with asserted strides, "
        "gelu_and_mul both-input backward + fused-bwd error archive "
        f"[tree={args.tree_label}, flag_gems={flag_gems.__file__}]"
        + (" [INJECT-FAIL SELFTEST]" if args.inject_fail else ""),
        flush=True,
    )

    build_cases()
    # ---- inputs: CPU values => stride reference; NPU tensors carry the layout ----
    inputs_cpu, inputs, layout_evidence = {}, {}, {}
    for name, (op, dtype, layout, cls), shape in CASES:
        if op == "gelu_and_mul":
            a_cpu = make_value_class(cls, shape, dtype)
            b_cpu = make_value_class(cls + "_mul", shape, dtype)
            a = apply_layout_npu(a_cpu.to(DEV), layout)
            b = apply_layout_npu(b_cpu.to(DEV), layout)
            inputs_cpu[name] = (apply_layout_cpu(a_cpu, layout), apply_layout_cpu(b_cpu, layout))
            inputs[name] = (a, b)
            pairs = (("a", a_cpu, a), ("b", b_cpu, b))
        else:
            x_cpu = make_value_class(cls, shape, dtype)
            x = apply_layout_npu(x_cpu.to(DEV), layout)
            inputs_cpu[name] = (apply_layout_cpu(x_cpu, layout),)
            inputs[name] = (x,)
            pairs = (("x", x_cpu, x),)
        ev = {}
        for tag, cpu_v, npu_v in pairs:
            ref = apply_layout_cpu(cpu_v, layout)
            ev[tag] = {"stride": list(npu_v.stride()), "ref_stride": list(ref.stride()), "is_contiguous": npu_v.is_contiguous()}
            if npu_v.numel() > 0:
                assert tuple(npu_v.stride()) == tuple(ref.stride()), f"{name}:{tag} npu stride {npu_v.stride()} != cpu ref {ref.stride()}"
                assert npu_v.is_contiguous() == ref.is_contiguous(), f"{name}:{tag} contiguity mismatch"
        layout_evidence[name] = ev

    # ---- P1: native reference (BEFORE enable) + CPU fp64 oracle ----
    native, oracles, in_shas = {}, {}, {}
    for name, (op, dtype, layout, cls), _ in CASES:
        x = inputs[name][0]
        in_shas[name] = sha256_tensor(x)
        try:
            if op == "gelu_and_mul":
                b = inputs[name][1]
                av = x.detach().requires_grad_(True)
                bv = b.detach().requires_grad_(True)
                y = F.gelu(av) * bv
                y.sum().backward()
                torch.npu.synchronize()
                native[name] = {"out": y.detach().cpu().clone(),
                                "grad": av.grad.detach().cpu().clone(),
                                "grad_b": bv.grad.detach().cpu().clone()}
                oracles[name] = {
                    "out": oracle_out(inputs_cpu[name][0], "gelu_none", inputs_cpu[name][1]),
                    "grad": oracle_grad(inputs_cpu[name][0], "gelu_none") * inputs_cpu[name][1].double(),
                    "grad_b": oracle_out(inputs_cpu[name][0], "gelu_none"),
                }
            else:
                xv = x.detach().requires_grad_(True)
                y = F.gelu(xv, approximate="none" if op == "gelu_none" else "tanh")
                y.sum().backward()
                torch.npu.synchronize()
                native[name] = {"out": y.detach().cpu().clone(), "grad": xv.grad.detach().cpu().clone()}
                oracles[name] = {"out": oracle_out(inputs_cpu[name][0], op), "grad": oracle_grad(inputs_cpu[name][0], op)}
        except Exception as e:
            native[name] = {"error": f"{type(e).__name__}: {e}"}

    # ---- P2: flag_gems (aten path, autograd-aware; hit evidence in probe1) ----
    flag_gems.enable()
    gems = {}
    for name, (op, dtype, layout, cls), _ in CASES:
        rec = {}
        try:
            if op == "gelu_and_mul":
                a = inputs[name][0]
                b = inputs[name][1]
                # direct fused kernel output (continuity with v6 comparison)
                yf = flag_gems.gelu_and_mul(a, b)
                torch.npu.synchronize()
                rec["out"] = yf.detach().cpu().clone()
                # backward on the DIRECT fused API with BOTH inputs participating in
                # the SAME call (review round 3, item 2): d/da and d/db are taken
                # from one flag_gems.gelu_and_mul(ad, bd) graph and compared below
                # against the pre-enable native grads and the fp64 oracle.
                try:
                    ad = a.detach().requires_grad_(True)
                    bd = b.detach().requires_grad_(True)
                    yf2 = flag_gems.gelu_and_mul(ad, bd)
                    yf2_requires_grad = bool(yf2.requires_grad)
                    yf2.sum().backward()
                    torch.npu.synchronize()
                    ga = ad.grad.detach().cpu().clone() if ad.grad is not None else None
                    gb = bd.grad.detach().cpu().clone() if bd.grad is not None else None
                    rec["fused_grad_a"] = ga
                    rec["fused_grad_b"] = gb
                    if ga is not None:
                        rec["fused_grad_a_sha"] = sha256_tensor(ga)
                    if gb is not None:
                        rec["fused_grad_b_sha"] = sha256_tensor(gb)
                    if ga is not None and gb is not None:
                        rec["fused_bwd"] = "ok"
                    else:
                        rec["fused_bwd"] = "partial"
                        rec["fused_bwd_note"] = (
                            f"direct-call grads populated: d/da={ga is not None} d/db={gb is not None} "
                            f"(y.requires_grad={yf2_requires_grad})"
                        )
                except Exception as be:
                    rec["fused_bwd"] = "error"
                    rec["fused_bwd_error"] = f"{type(be).__name__}: {be}"
                # aten-path backward under enable: both inputs (compared below)
                av = a.detach().requires_grad_(True)
                bv = b.detach().requires_grad_(True)
                ya = F.gelu(av) * bv
                ya.sum().backward()
                torch.npu.synchronize()
                rec["aten_out_sha"] = sha256_tensor(ya.detach().cpu())
                rec["grad"] = av.grad.detach().cpu().clone()
                rec["grad_b"] = bv.grad.detach().cpu().clone()
            else:
                xv = inputs[name][0].detach().requires_grad_(True)
                y = F.gelu(xv, approximate="none" if op == "gelu_none" else "tanh")
                y.sum().backward()
                torch.npu.synchronize()
                rec["out"] = y.detach().cpu().clone()
                rec["grad"] = xv.grad.detach().cpu().clone()
            if args.inject_fail and name == INJECT_CASE:
                rec["out"] = rec["out"] * 2  # deterministic corruption -> must FAIL
            rec["out_sha"] = sha256_tensor(rec["out"])
            if rec.get("grad") is not None:
                rec["grad_sha"] = sha256_tensor(rec["grad"])
            if rec.get("grad_b") is not None:
                rec["grad_b_sha"] = sha256_tensor(rec["grad_b"])
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        gems[name] = rec

    # ---- compare via production comparator ----
    rows = []
    for name, (op, dtype, layout, cls), _ in CASES:
        n, gm = native.get(name, {}), gems.get(name, {})
        row = {"case": name, "op": op, "dtype": dtype, "layout": layout, "value_class": cls,
               "tree": args.tree_label, "input_sha": in_shas.get(name),
               "input_layout_evidence": layout_evidence.get(name)}
        if "error" in n or "error" in gm:
            row["native_error"] = n.get("error")
            row["gems_error"] = gm.get("error")
            row["verdict"] = "FAIL"
            row["fail_reasons"] = ["exception"]
            rows.append(row)
            continue
        try:
            ev = C.compare_case(
                n["out"], gm["out"], n.get("grad"), gm.get("grad"),
                oracles[name]["out"], oracles[name].get("grad"), dtype,
            )
            row.update(ev)
            row["gems_out_sha"] = gm.get("out_sha")
            row["gems_grad_sha"] = gm.get("grad_sha")
            o_out = oracles[name]["out"]
            row["out_verdict"] = out_only_verdict(n["out"], gm["out"], o_out, dtype)
            row["composite_da_verdict"] = grad_only_verdict(n["out"], n.get("grad"), gm.get("grad"), o_out, oracles[name].get("grad"), dtype)
            row["verdict"] = verdict_worst(row["out_verdict"], row["composite_da_verdict"])
            if op == "gelu_and_mul":
                row["fused_bwd"] = gm.get("fused_bwd")
                row["fused_bwd_error"] = gm.get("fused_bwd_error")
                row["aten_out_sha"] = gm.get("aten_out_sha")
                # second input gradient comparison (d/da primary, d/db secondary)
                ev_b = C.compare_case(
                    n["out"], gm["out"], n.get("grad_b"), gm.get("grad_b"),
                    oracles[name]["out"], oracles[name].get("grad_b"), dtype,
                )
                for k, v in ev_b.items():
                    if k == "verdict":
                        continue
                    row["grad_b_" + k] = v
                row["gems_grad_b_sha"] = gm.get("grad_b_sha")
                row["fused_grad_a_sha"] = gm.get("fused_grad_a_sha")
                row["fused_grad_b_sha"] = gm.get("fused_grad_b_sha")
                # SEPARATED verdicts (review round 4): forward-only, and per-path
                # gradient-only gates — the joint verdict let the F-5 forward
                # misorder leak into the gradient columns.
                o_out = oracles[name]["out"]
                row["out_verdict"] = out_only_verdict(n["out"], gm["out"], o_out, dtype)
                row["composite_da_verdict"] = grad_only_verdict(n["out"], n.get("grad"), gm.get("grad"), o_out, oracles[name].get("grad"), dtype)
                row["composite_db_verdict"] = grad_only_verdict(n["out"], n.get("grad_b"), gm.get("grad_b"), o_out, oracles[name].get("grad_b"), dtype)
                row["fused_da_verdict"] = grad_only_verdict(n["out"], n.get("grad"), gm.get("fused_grad_a"), o_out, oracles[name].get("grad"), dtype)
                row["fused_db_verdict"] = grad_only_verdict(n["out"], n.get("grad_b"), gm.get("fused_grad_b"), o_out, oracles[name].get("grad_b"), dtype)
                row["paths"] = {
                    "forward_output": "flag_gems.gelu_and_mul(a,b) direct kernel",
                    "composite_grads": "F.gelu(a)*b under enable (gelu_backward kernel + native mul)",
                    "direct_grads": "flag_gems.gelu_and_mul(a,b) backward, both inputs in one call",
                }
                row["verdict"] = verdict_worst(
                    row["out_verdict"], row["composite_da_verdict"], row["composite_db_verdict"],
                    row["fused_da_verdict"], row["fused_db_verdict"],
                )
            row["ftz_definition"] = "oracle(|y|) < dtype min normal; raw-bit comparison"
            row["oracle_device"] = "cpu-fp64"
        except Exception as e:
            import traceback
            row["verdict"] = "FAIL"
            row["fail_reasons"] = [f"comparator_exception:{type(e).__name__}: {e}"]
            row["comparator_traceback"] = traceback.format_exc()[-800:]
        rows.append(row)

    hard = sum(1 for r in rows if r["verdict"] == "FAIL")
    difft = sum(1 for r in rows if r["verdict"] == "DIFF")
    passed = sum(1 for r in rows if r["verdict"] == "PASS")
    fused_bwd_errors = sum(1 for r in rows if r.get("fused_bwd") == "error")
    summary = {"total": len(rows), "passed": passed, "diff": difft, "hard_failed": hard,
               "tree": args.tree_label,
               "note": "hard_failed excludes DIFF; exit code is 1 iff hard_failed > 0",
               "inject_fail": bool(args.inject_fail),
               "injected_case": INJECT_CASE if args.inject_fail else None,
               "inject_baseline_expected": "PASS",
               "fused_bwd_error_cases": fused_bwd_errors}
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)
    print(json.dumps(summary))
    for r in rows:
        if r["verdict"] != "PASS":
            print(r["verdict"] + ":", json.dumps(r)[:240])
    sys.exit(1 if hard else 0)


if __name__ == "__main__":
    main()

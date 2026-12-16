# Regression matrix for pow-square-ascend (FLAG-OP/flag-fixes issue #26).
#
# Compares FlagGems pow.Tensor_Scalar / pow_.Scalar against native ATen on the
# same NPU across dtype x exponent, special values, non-contiguous inputs and
# in-place variants. Runs as a two-phase driver so the native side is measured
# in a process that never imports flag_gems (only_enable mutates the global
# aten library, which would poison the reference):
#
#   python3 test_pow_square_regression.py --phase native <dump.pt>
#   python3 test_pow_square_regression.py --phase gems   <dump.pt>
#
# The driver spawns both phases, compares bitwise (NaN-tolerant, zero-sign
# carried by the bits), records per-case output SHA256 for both sides so the
# PR can prove byte-level before/after equality of non-target cases, and exits
# non-zero on strict failures. Strict bitwise requirement (issue acceptance):
# FP32 with exponent 2/2.0 must be bitwise equal to native everywhere except
# the known pre-existing transpose defect (informational, tracked separately).
# Non-fp32 bases are out of fix scope by design (review round 1): their exp=2
# cases stay on the generic path and are informational.
#
# include list uses IMPLEMENTATION (function) names — the only_enable fast
# path matches FULL_CONFIG_BY_FUNC keys, which are function __name__s
# (op_registrar.py:67-96); "pow_.Scalar" as an op name would silently register
# nothing. c107b31 mapping: pow.Tensor_Scalar -> pow_tensor_scalar,
# pow_.Scalar -> pow_tensor_scalar_ (src/flag_gems/__init__.py:894-896).

import hashlib
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness_verdict import inplace_verdict, routing_verdict  # noqa: E402

PHASES = ("native", "gems")

CASES = []


def case(name, make_input, exponent, in_place=False, strict=False):
    CASES.append((name, make_input, exponent, in_place, strict))


rng = torch.Generator().manual_seed(30)
main_x = (torch.randn((1, 256, 1024), generator=rng) / 64).bfloat16().float()
main_x.flatten()[2331] = -0.0002288818359375


def cast_input(dtype):
    if dtype in (torch.int64, torch.int32):
        return torch.randint(-1000, 1000, (64,), generator=rng, dtype=dtype)
    if dtype is torch.bool:
        return torch.tensor([True, False, True, True], dtype=torch.bool)
    return main_x.to(dtype)


DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int64,
    torch.int32,
    torch.bool,
]
CONTROL_EXPONENTS = [3, 2.5, -2, -1, 0, 1, 0.5, -0.5, 7]

for dtype in DTYPES:
    for exponent in (2, 2.0):
        # Non-fp32 bases intentionally stay on the generic path (fix scope is
        # float32); their exp=2 divergence from native is pre-existing and the
        # before/after output SHA256 equality proves behavior is unchanged.
        case(
            f"dtype={dtype} exp={exponent!r}",
            lambda dtype=dtype: cast_input(dtype),
            exponent,
            strict=(dtype is torch.float32),
        )
for dtype in DTYPES:
    if dtype in (torch.int64, torch.int32, torch.bool):
        continue
    for exponent in CONTROL_EXPONENTS:
        case(
            f"dtype={dtype} exp={exponent!r}",
            lambda dtype=dtype: cast_input(dtype),
            exponent,
        )

# reviewer counterexample (issue #26 review round 1): 4097**2 = 16785409 > 2**24
# is not representable in fp32; the generic path (kept for ints by design)
# rounds it — informational, must be identical before/after via output SHA256.
case(
    "int-big=4097 exp=2",
    lambda: torch.tensor([4097, -4097, 4096, 8192], dtype=torch.int64),
    2,
)
case(
    "int-big=4097 exp=2.0",
    lambda: torch.tensor([4097, -4097, 4096, 8192], dtype=torch.int64),
    2.0,
)
case(
    "int-big=4097 exp=3",
    lambda: torch.tensor([4097, -4097, 4096, 8192], dtype=torch.int64),
    3,
)

case("in-place fp32 exp=2", lambda: main_x, 2, in_place=True, strict=True)
case("in-place fp32 exp=2.0", lambda: main_x, 2.0, in_place=True, strict=True)
case("in-place fp32 exp=3 (control)", lambda: main_x, 3, in_place=True)
case("in-place bf16 exp=2 (out of scope)", lambda: main_x.to(torch.bfloat16), 2)

specials = {
    "pos-zero": [0.0, 1.0, -1.0, 2.0],
    "neg-zero": [-0.0, 1.0, 2.0, -3.0],
    "nan": [float("nan"), 1.5, -2.5, 4.0],
    "inf": [float("inf"), float("-inf"), 1.0, 0.5],
    "tiny-denormal": [1e-40, 2e-40, 1e-39, -1e-40],
    "tiny-normal": [1e-38, 1.1754944e-38, 3e-38, -1e-38],
    "near-overflow": [3e38, 1.5e38, 2e38, -3e38],
    "probe": [-0.0002288818359375, 0.5, -0.25, 123.0],
}
for label, vals in specials.items():
    for exponent in (2, 2.0):
        case(
            f"special={label} exp={exponent!r}",
            lambda vals=vals: torch.tensor(vals, dtype=torch.float32),
            exponent,
            strict=True,
        )

base = main_x.reshape(1, 256, 1024)


def nc_slice():
    return base[:, ::2, :]


def nc_transpose():
    return base.transpose(1, 2)


def nc_flip():
    return base.flip(-1)


for label, fn in (("slice", nc_slice), ("transpose", nc_transpose), ("flip", nc_flip)):
    for exponent in (2, 2.0):
        # transpose is a known pre-existing FlagGems failure (pow-specific,
        # transposed-input handling; present on the unpatched baseline with the
        # generic powf path). It is informational here — tracked independently,
        # see reports/diagnosis.md "Pre-existing issues not in scope".
        case(
            f"noncontig={label} exp={exponent!r}",
            fn,
            exponent,
            strict=(label != "transpose"),
        )


def bitwise_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    eq = a_flat.view(torch.uint8) == b_flat.view(torch.uint8)
    if a.dtype.is_floating_point:
        both_nan = torch.isnan(a_flat) & torch.isnan(b_flat)
        if both_nan.any():
            bytes_per = eq.numel() // both_nan.numel()
            eq = eq | both_nan.repeat_interleave(bytes_per)
    return bool(eq.all())


def sha256_tensor(t):
    return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def float_class(x):
    if not x.dtype.is_floating_point:
        return None
    return {
        "neg_zero": int(((x == 0) & x.signbit()).sum()),
        "pos_zero": int(((x == 0) & ~x.signbit()).sum()),
        "nan": int(torch.isnan(x).sum()),
        "inf": int(torch.isinf(x).sum()),
    }


def run_phase_native(dump_path):
    import torch_npu  # noqa: F401

    out = {}
    for name, make_input, exponent, in_place, _strict in CASES:
        try:
            x = make_input()
        except Exception as exc:  # noqa: BLE001
            out[name] = {"status": "input-error", "error": repr(exc)}
            continue
        dx = x.to("npu")
        try:
            if in_place:
                ret = dx.pow_(exponent)
                result = dx.cpu().contiguous()
                out[name] = {
                    "status": "ok",
                    "tensor": result,
                    "returns_input": ret is dx,
                }
            else:
                result = torch.pow(dx, exponent).cpu().contiguous()
                out[name] = {"status": "ok", "tensor": result}
            out[name]["output_sha256"] = sha256_tensor(result)
        except Exception as exc:  # noqa: BLE001
            out[name] = {"status": "native-error", "error": repr(exc)}
            continue
    torch.save(out, dump_path)
    print(f"native phase done: {sum(v['status'] == 'ok' for v in out.values())}/{len(CASES)} cases")
    return 0


def run_phase_gems(dump_path):
    import torch_npu  # noqa: F401
    import flag_gems
    from torch.profiler import ProfilerActivity, profile

    flag_gems.only_enable(include=["pow_tensor_scalar", "pow_tensor_scalar_"])
    natives = torch.load(dump_path, weights_only=False)
    out = {}
    for name, make_input, exponent, in_place, _strict in CASES:
        try:
            x = make_input()
        except Exception as exc:  # noqa: BLE001
            out[name] = {"status": "input-error", "error": repr(exc)}
            continue
        try:
            if in_place:
                dx = x.to("npu")
                ret = dx.pow_(exponent)
                result = dx.cpu().contiguous()
                out[name] = {"status": "ok", "tensor": result, "returns_input": ret is dx}
            else:
                result = torch.pow(x.to("npu"), exponent).cpu().contiguous()
                out[name] = {"status": "ok", "tensor": result}
            out[name]["output_sha256"] = sha256_tensor(result)
        except Exception as exc:  # noqa: BLE001
            out[name] = {"status": "gems-error", "error": repr(exc)}
            continue

    routing = {}
    probe = main_x.to("npu")
    probes = (
        ("pow exp=2", lambda: torch.pow(probe, 2)),
        ("pow exp=2.0", lambda: torch.pow(probe, 2.0)),
        ("pow exp=3", lambda: torch.pow(probe, 3)),
        ("pow_ exp=2", lambda: probe.pow_(2)),
        ("pow_ exp=2.0", lambda: probe.pow_(2.0)),
        ("pow_ exp=3", lambda: probe.pow_(3)),
    )
    for label, fn in probes:
        fn()  # compile outside the profiler window
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            fn()
        routing[label] = sorted(
            {
                e.name
                for e in prof.events()
                if "kernel_rank" in e.name or e.name.startswith(("pow_func", "pow2_"))
            }
        )
    torch.save({"results": out, "routing": routing}, dump_path + ".gems")
    print(f"gems phase done: {sum(v['status'] == 'ok' for v in out.values())}/{len(CASES)} cases")
    for label, names in routing.items():
        print(f"routing {label}: {names}")
    return 0


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--phase":
        phase, dump_path = sys.argv[2], sys.argv[3]
        if phase == "native":
            return run_phase_native(dump_path)
        if phase == "gems":
            return run_phase_gems(dump_path)
        raise SystemExit(f"unknown phase {phase}")

    import tempfile
    import time

    budget = float(os.environ.get("FLAG_FIXES_COMMAND_TIMEOUT", "0") or 0)
    deadline = time.monotonic() + budget if budget > 0 else None
    with tempfile.TemporaryDirectory() as tmp:
        dump = os.path.join(tmp, "natives.pt")
        env = dict(os.environ)
        for phase in PHASES:
            timeout = None if deadline is None else max(1.0, deadline - time.monotonic())
            proc = subprocess.run(
                [sys.executable, __file__, "--phase", phase, dump],
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            print(f"--- {phase} phase rc={proc.returncode}")
            if proc.stdout:
                print(proc.stdout.strip())
            if proc.returncode != 0:
                print(proc.stderr[-4000:])
                return 1
        natives = torch.load(dump, weights_only=False)
        gems_bundle = torch.load(dump + ".gems", weights_only=False)
        gems = gems_bundle["results"]

    rows = []
    for name, _make, _exp, _ip, strict in CASES:
        n, g = natives.get(name, {}), gems.get(name, {})
        n_status, g_status = n.get("status"), g.get("status")
        row = {"case": name, "strict": strict, "native": n_status, "gems": g_status}
        if n_status == "ok" and g_status == "ok":
            nt, gt = n["tensor"], g["tensor"]
            ok = bitwise_equal(gt, nt)
            row["bitwise_equal_native"] = ok
            row["native_output_sha256"] = n["output_sha256"]
            row["gems_output_sha256"] = g["output_sha256"]
            if _ip:
                row["native_returns_input"] = n.get("returns_input")
                row["gems_returns_input"] = g.get("returns_input")
            row["status"] = ("PASS" if ok else "FAIL") if strict else ("PASS" if ok else "DIVERGES")
            if not ok:
                row["shape_equal"] = gt.dtype == nt.dtype and gt.shape == nt.shape
                row["native_class"] = float_class(nt)
                row["gems_class"] = float_class(gt)
                if gt.dtype == nt.dtype:
                    row["diff_bytes"] = int(
                        (gt.reshape(-1).view(torch.uint8) != nt.reshape(-1).view(torch.uint8)).sum()
                    )
        elif n_status != "ok":
            row["status"] = "native-error"
            row["error"] = n.get("error")
        else:
            row["status"] = "gems-error"
            row["error"] = g.get("error")
        rows.append(row)
        print(f"[{row['status']:>12}] {name}")

    strict_fail = [r for r in rows if r["status"] == "FAIL"]
    diverges = [r for r in rows if r["status"] == "DIVERGES"]
    errors = [r for r in rows if r["status"].endswith("-error")]
    # routing and in-place semantics are part of the verdict (review round 3,
    # item 3): missing/empty/wrong-kernel routing or pow_ not returning the
    # input object must fail the run even when all numeric cases agree.
    routing_ok, routing_failures = routing_verdict(gems_bundle.get("routing"))
    inplace_cases = [name for name, _m, _e, ip, _s in CASES if ip]
    inplace_ok, inplace_failures = inplace_verdict(natives, gems, inplace_cases)
    summary = {
        "total": len(rows),
        "pass": sum(r["status"] == "PASS" for r in rows),
        "strict_fail": len(strict_fail),
        "diverges": len(diverges),
        "errors": len(errors),
        "diverge_cases": [r["case"] for r in diverges],
        "error_cases": [(r["case"], r.get("error")) for r in errors],
        "routing_failures": routing_failures,
        "inplace_semantics_failures": inplace_failures,
        "routing": gems_bundle["routing"],
    }
    print(json.dumps({"summary": summary}, indent=2))
    json_path = os.environ.get("REGRESSION_JSON")
    if not json_path:
        json_path = os.path.join(tempfile.mkdtemp(prefix="pow-square-"), "regression-results.json")
        print(f"results JSON (transient): {json_path}")
    with open(json_path, "w") as f:
        json.dump({"results": rows, "summary": summary}, f, indent=2)
    verdict = "PASS" if not strict_fail and not errors and routing_ok and inplace_ok else "FAIL"
    if not routing_ok:
        print("ROUTING FAILURES:", routing_failures)
    if not inplace_ok:
        print("IN-PLACE SEMANTICS FAILURES:", inplace_failures)
    print("VERDICT:", verdict, flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

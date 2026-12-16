# Offline negative regression for the shared verdict functions
# (harness_verdict.py) — runs on CPU only, no NPU required (issue #26 review
# round 3, item 1: "允许提取独立判定函数，方便在没有 NPU 时回归").
#
# Each scenario flips exactly one thing and asserts the verdict rejects it
# with the specific failure named; the healthy fixture must pass. Scenarios
# cover the review-simulated escapes:
#   - RMSNorm: missing whole group on BOTH sides (seed3), both sides empty,
#     missing stage (final), shape mismatch, dtype mismatch, bitwise diff
#   - repro: only-2.0-broken (reason must name ONLY 2.0), only-int-2-broken,
#     routing missing/leaked
#   - routing: empty dict, missing entry, empty list (native fallback),
#     control exponent on the square kernel, square kernel missing
#   - in-place: returns_input False / missing field, healthy True

import json
import os
import sys

# CPU-only by design: keep device backends (torch_npu) from auto-loading so
# this regression can run on any machine (issue #26 review round 3, item 1).
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch  # noqa: E402

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from harness_verdict import (  # noqa: E402
    EXPECTED_INPUTS,
    EXPECTED_STAGES,
    inplace_verdict,
    repro_verdict,
    rmsnorm_verdict,
    routing_verdict,
)

SHAPE = (1, 4, 8)  # small CPU fixtures


def make_stage(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(SHAPE, generator=g)


def healthy_rmsnorm():
    natives = {n: {s: make_stage(hash((n, s)) % 1000) for s in EXPECTED_STAGES} for n in EXPECTED_INPUTS}
    gems = {n: {s: t.clone() for s, t in items.items()} for n, items in natives.items()}
    return natives, gems


def drop_group(bundle, name):
    return {k: v for k, v in bundle.items() if k != name}


def drop_stage(bundle, stage):
    return {n: {s: t for s, t in items.items() if s != stage} for n, items in bundle.items()}


results = []


def check(name, expected_outcome, failures=None, expect_failures=None):
    # expected_outcome: for positive scenarios pass `ok` (must be True); for
    # negative scenarios pass `ok == False` (must be True iff the verdict
    # rejected the corrupted fixture).
    detail_ok = True
    if expect_failures is not None and failures is not None:
        for expected in expect_failures:
            if not any(expected in f for f in failures):
                detail_ok = False
    passed = bool(expected_outcome) and detail_ok
    results.append({"scenario": name, "pass": passed, "ok": expected_outcome, "failures": failures})
    print(f"[{'PASS' if passed else 'FAIL':>4}] {name}" + (f" failures={failures}" if failures is not None and not passed else ""))
    return passed


all_ok = True

# --- RMSNorm verdict ---
natives, gems = healthy_rmsnorm()
ok, failures, report = rmsnorm_verdict(natives, gems)
all_ok &= check("rmsnorm healthy 4x4", ok == True and len(report) == 16, failures)  # noqa: E712

ok, failures, _ = rmsnorm_verdict(drop_group(natives, "seed3"), drop_group(gems, "seed3"))
all_ok &= check(
    "rmsnorm both sides missing seed3 group",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["native:seed3:group-missing", "gems:seed3:group-missing"],
)

ok, failures, _ = rmsnorm_verdict({}, {})
all_ok &= check(
    "rmsnorm both sides empty dicts",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["native:sides:empty", "gems:sides:empty", "native:issue-fixed:group-missing"],
)

ok, failures, _ = rmsnorm_verdict(drop_stage(natives, "final"), drop_stage(gems, "final"))
all_ok &= check(
    "rmsnorm both sides missing final stage",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["native:issue-fixed:final:missing", "gems:seed2:final:missing"],
)

one_sided = healthy_rmsnorm()
one_sided[1]["seed1"]["rsqrt"] = None
ok, failures, _ = rmsnorm_verdict(one_sided[0], one_sided[1])
all_ok &= check(
    "rmsnorm gems-side stage missing only",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["gems:seed1:rsqrt:missing"],
)

shape_bad = healthy_rmsnorm()
shape_bad[1]["seed2"]["mean"] = shape_bad[1]["seed2"]["mean"][..., :-1]
ok, failures, _ = rmsnorm_verdict(shape_bad[0], shape_bad[1])
all_ok &= check(
    "rmsnorm shape mismatch",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["compare:seed2:mean:shape"],
)

dtype_bad = healthy_rmsnorm()
dtype_bad[1]["seed2"]["square"] = dtype_bad[1]["seed2"]["square"].to(torch.float64)
ok, failures, _ = rmsnorm_verdict(dtype_bad[0], dtype_bad[1])
all_ok &= check(
    "rmsnorm dtype mismatch",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["compare:seed2:square:dtype"],
)

bit_bad = healthy_rmsnorm()
bit_bad[1]["seed3"]["final"] = bit_bad[1]["seed3"]["final"].clone()
bit_bad[1]["seed3"]["final"].view(torch.int16).flatten()[0] += 1
ok, failures, _ = rmsnorm_verdict(bit_bad[0], bit_bad[1])
all_ok &= check(
    "rmsnorm bitwise diff",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["compare:seed3:final:bitwise"],
)

# --- repro verdict ---
healthy_results = {
    "mul": {"mismatch": 0, "max_ulp": 0},
    "square": {"mismatch": 0, "max_ulp": 0},
    "native pow 2": {"mismatch": 0, "max_ulp": 0},
    "native pow 2.0": {"mismatch": 0, "max_ulp": 0},
    "flaggems pow 2": {"mismatch": 0, "max_ulp": 0},
    "flaggems pow 2.0": {"mismatch": 0, "max_ulp": 0},
}
# repro verdict consumes the repro script's 2-entry routing; routing_verdict
# consumes the regression script's 6-entry table — separate fixtures.
healthy_repro_routing = {
    "exp=2": ["pow2_square_func_tensor_scalar_kernel_rank_1"],
    "exp=3": ["pow_func_tensor_scalar_kernel_rank_1"],
}
healthy_routing = {
    "pow exp=2": ["pow2_square_func_tensor_scalar_kernel_rank_1"],
    "pow exp=2.0": ["pow2_square_func_tensor_scalar_kernel_rank_1"],
    "pow_ exp=2": ["pow2_square_func_tensor_scalar_kernel_rank_1"],
    "pow_ exp=2.0": ["pow2_square_func_tensor_scalar_kernel_rank_1"],
    "pow exp=3": ["pow_func_tensor_scalar_kernel_rank_1"],
    "pow_ exp=3": ["pow_func_tensor_scalar_kernel_rank_1"],
}
ok, reasons = repro_verdict(healthy_results, healthy_repro_routing)
all_ok &= check("repro healthy", ok == True and reasons == [], reasons)  # noqa: E712

only20 = {**healthy_results, "flaggems pow 2.0": {"mismatch": 1, "max_ulp": 1}}
ok, reasons = repro_verdict(only20, healthy_repro_routing)
all_ok &= check(
    "repro only-2.0-broken: reason names ONLY 2.0",
    ok == False  # noqa: E712
    and "flaggems pow 2.0 deviation" in reasons
    and "flaggems pow 2 deviation" not in reasons
    and len(reasons) == 1,
    reasons,
    expect_failures=["flaggems pow 2.0 deviation"],
)

only2 = {**healthy_results, "flaggems pow 2": {"mismatch": 1, "max_ulp": 1}}
ok, reasons = repro_verdict(only2, healthy_repro_routing)
all_ok &= check(
    "repro only-int-2-broken: reason names ONLY int 2",
    ok == False  # noqa: E712
    and "flaggems pow 2 deviation" in reasons
    and "flaggems pow 2.0 deviation" not in reasons,
    reasons,
    expect_failures=["flaggems pow 2 deviation"],
)

ok, reasons = repro_verdict(healthy_results, {})
all_ok &= check(
    "repro routing empty",
    ok == False,  # noqa: E712
    reasons,
    expect_failures=["square kernel not hit for exp=2", "generic kernel missing for control exp=3"],
)

# --- routing verdict ---
ok, failures = routing_verdict(healthy_routing)
all_ok &= check("routing healthy 6 entries", ok == True and failures == [], failures)  # noqa: E712

ok, failures = routing_verdict({})
all_ok &= check(
    "routing empty dict",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["routing:pow exp=2:entry-missing", "routing:pow_ exp=3:entry-missing"],
)

partial = {k: v for k, v in healthy_routing.items() if k != "pow_ exp=2.0"}
ok, failures = routing_verdict(partial)
all_ok &= check(
    "routing missing pow_ exp=2.0 entry",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["routing:pow_ exp=2.0:entry-missing"],
)

fallback = {**healthy_routing, "pow exp=2": []}
ok, failures = routing_verdict(fallback)
all_ok &= check(
    "routing empty list (native fallback)",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["routing:pow exp=2:empty-or-native-fallback"],
)

wrong_control = {**healthy_routing, "pow exp=3": ["pow2_square_func_tensor_scalar_kernel_rank_1"]}
ok, failures = routing_verdict(wrong_control)
all_ok &= check(
    "routing control exponent on square kernel",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["routing:pow exp=3:unexpected-kernel:pow2_square", "routing:pow exp=3:expected-kernel-missing:pow_func"],
)

missing_square = {**healthy_routing, "pow_ exp=2": ["pow_func_tensor_scalar_kernel_rank_1"]}
ok, failures = routing_verdict(missing_square)
all_ok &= check(
    "routing in-place square kernel missing",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["routing:pow_ exp=2:expected-kernel-missing:pow2_square"],
)

# --- in-place verdict ---
inplace_cases = ("in-place fp32 exp=2", "in-place fp32 exp=3 (control)")
healthy_inplace = {
    "in-place fp32 exp=2": {"status": "ok", "returns_input": True},
    "in-place fp32 exp=3 (control)": {"status": "ok", "returns_input": True},
}
ok, failures = inplace_verdict(healthy_inplace, healthy_inplace, inplace_cases)
all_ok &= check("in-place healthy returns_input True", ok == True and failures == [], failures)  # noqa: E712

new_object = {**healthy_inplace, "in-place fp32 exp=2": {"status": "ok", "returns_input": False}}
ok, failures = inplace_verdict(healthy_inplace, new_object, inplace_cases)
all_ok &= check(
    "in-place gems returns new object",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["gems:in-place fp32 exp=2:returns-input-not-true"],
)

missing_field = {"in-place fp32 exp=2": {"status": "ok"}}
ok, failures = inplace_verdict(healthy_inplace, missing_field, inplace_cases)
all_ok &= check(
    "in-place returns_input field missing",
    ok == False,  # noqa: E712
    failures,
    expect_failures=["gems:in-place fp32 exp=2:returns-input-not-true"],
)

print(json.dumps({"results": results, "all_ok": all_ok}, indent=2))
print("VERDICT:", "PASS (offline verdict regressions wired)" if all_ok else "FAIL", flush=True)
sys.exit(0 if all_ok else 1)

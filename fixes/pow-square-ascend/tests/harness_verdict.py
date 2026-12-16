# Pure verdict functions shared by the device harnesses and the offline
# negative regressions (tests/test_harness_verdict_offline.py). No NPU is
# required: torch CPU tensors suffice, so the acceptance wiring can be
# regression-tested on any machine (issue #26 review round 3, item 1
# "允许提取独立判定函数，方便在没有 NPU 时回归").
#
# Verdicts:
#   repro_verdict     - issue repro acceptance (native sanity gate, FlagGems
#                       pow 2 AND 2.0 bitwise, routing hit/leak)
#   rmsnorm_verdict   - caller acceptance over the COMPLETE expected input x
#                       stage matrix (presence on both sides, shape, dtype,
#                       bitwise) — missing groups/stages/empty sides are
#                       failures, never silent passes
#   routing_verdict   - 6-entry routing table (pow / pow_ x 2 / 2.0 / 3):
#                       exp=2/2.0 must hit the square kernel and NOT the
#                       generic one, exp=3 the reverse
#   inplace_verdict   - in-place semantics: pow_ must return the input object
#                       itself (returns_input True) on both sides
#
# Every failure string names the side, the input/entry and the stage/reason.

import os

# Guard: callers that need a device-free run (tests/test_harness_verdict_offline.py)
# set TORCH_DEVICE_BACKEND_AUTOLOAD=0 before importing this module; device
# harnesses import torch/torch_npu first anyway, so this is a no-op there.
if "TORCH_DEVICE_BACKEND_AUTOLOAD" not in os.environ and os.environ.get("POWSQUARE_CPU_ONLY") == "1":
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import torch  # noqa: E402

EXPECTED_INPUTS = ("issue-fixed", "seed1", "seed2", "seed3")
EXPECTED_STAGES = ("square", "mean", "rsqrt", "final")

REPRO_REFERENCE_KEYS = ("mul", "square", "native pow 2", "native pow 2.0")
REPRO_GEMS_KEYS = ("flaggems pow 2", "flaggems pow 2.0")
SQUARE_KERNEL = "pow2_square_func_tensor_scalar"
GENERIC_KERNEL = "pow_func_tensor_scalar"

ROUTING_EXPECTATIONS = {
    "pow exp=2": (SQUARE_KERNEL, GENERIC_KERNEL),
    "pow exp=2.0": (SQUARE_KERNEL, GENERIC_KERNEL),
    "pow_ exp=2": (SQUARE_KERNEL, GENERIC_KERNEL),
    "pow_ exp=2.0": (SQUARE_KERNEL, GENERIC_KERNEL),
    "pow exp=3": (GENERIC_KERNEL, SQUARE_KERNEL),
    "pow_ exp=3": (GENERIC_KERNEL, SQUARE_KERNEL),
}


def _exact(st):
    return st.get("mismatch") == 0 and st.get("max_ulp") == 0


def repro_verdict(results, routing):
    """Acceptance for the issue repro. Returns (ok, reasons)."""
    reasons = []
    for name in REPRO_REFERENCE_KEYS:
        st = results.get(name)
        if st is None:
            reasons.append(f"reference-missing:{name}")
        elif not _exact(st):
            reasons.append(f"reference-deviation:{name}")
    for name in REPRO_GEMS_KEYS:
        st = results.get(name)
        if st is None:
            reasons.append(f"gems-missing:{name}")
        elif not _exact(st):
            reasons.append(f"{name} deviation")
    square_routed = any(SQUARE_KERNEL in n for n in routing.get("exp=2", []))
    generic_routed = any(GENERIC_KERNEL in n for n in routing.get("exp=3", []))
    if not square_routed:
        reasons.append("square kernel not hit for exp=2")
    if not generic_routed:
        reasons.append("generic kernel missing for control exp=3")
    if any(SQUARE_KERNEL in n for n in routing.get("exp=3", [])):
        reasons.append("square fast path leaked to control exp=3")
    return (not reasons), reasons


def _bitwise_equal(a, b):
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


def rmsnorm_verdict(natives, gems, expected_inputs=EXPECTED_INPUTS, expected_stages=EXPECTED_STAGES):
    """Caller acceptance over the complete expected matrix.

    Returns (ok, failures, report). A failure string always names
    side:input:stage:reason. Missing groups, missing stages, empty sides,
    shape/dtype mismatches and bitwise differences are all failures.
    """
    import torch

    failures = []
    report = {}
    if not isinstance(natives, dict):
        failures.append("native:sides:not-a-dict")
        natives = {}
    if not isinstance(gems, dict):
        failures.append("gems:sides:not-a-dict")
        gems = {}
    if not natives:
        failures.append("native:sides:empty")
    if not gems:
        failures.append("gems:sides:empty")
    for name in expected_inputs:
        n_item = natives.get(name)
        g_item = gems.get(name)
        if not isinstance(n_item, dict):
            failures.append(f"native:{name}:group-missing")
        if not isinstance(g_item, dict):
            failures.append(f"gems:{name}:group-missing")
        if not isinstance(n_item, dict) or not isinstance(g_item, dict):
            continue
        for stage in expected_stages:
            n_t = n_item.get(stage)
            g_t = g_item.get(stage)
            if n_t is None:
                failures.append(f"native:{name}:{stage}:missing")
            if g_t is None:
                failures.append(f"gems:{name}:{stage}:missing")
            if n_t is None or g_t is None:
                continue
            if n_t.shape != g_t.shape:
                failures.append(f"compare:{name}:{stage}:shape")
                continue
            if n_t.dtype != g_t.dtype:
                failures.append(f"compare:{name}:{stage}:dtype")
                continue
            equal = _bitwise_equal(g_t, n_t)
            is_fp32 = n_t.dtype == torch.float32
            if is_fp32:
                bits = g_t.view(torch.int32).to(torch.int64) - n_t.view(torch.int32).to(torch.int64)
            else:
                bits = g_t.view(torch.int16).to(torch.int64) - n_t.view(torch.int16).to(torch.int64)
            report[f"{name}/{stage}"] = {
                "elements": int(n_t.numel()),
                "bit_diff": int((g_t.view(torch.uint8) != n_t.view(torch.uint8)).sum()),
                "diff_elements": int((bits != 0).sum()),
                "max_ulp": int(bits.abs().max()) if is_fp32 else None,
                "bitwise_equal": equal,
            }
            if not equal:
                failures.append(f"compare:{name}:{stage}:bitwise")
    return (not failures), failures, report


def routing_verdict(routing):
    """6-entry routing acceptance. Returns (ok, failures)."""
    failures = []
    if not isinstance(routing, dict):
        return False, ["routing:not-a-dict"]
    for entry, (must, must_not) in ROUTING_EXPECTATIONS.items():
        names = routing.get(entry)
        if names is None:
            failures.append(f"routing:{entry}:entry-missing")
            continue
        if not isinstance(names, (list, tuple)) or len(names) == 0:
            failures.append(f"routing:{entry}:empty-or-native-fallback")
            continue
        if not any(must in n for n in names):
            failures.append(f"routing:{entry}:expected-kernel-missing:{must}")
        if any(must_not in n for n in names):
            failures.append(f"routing:{entry}:unexpected-kernel:{must_not}")
    return (not failures), failures


def inplace_verdict(natives, gems, case_names):
    """In-place semantics: pow_ must return the input object on both sides.

    Returns (ok, failures). Cases whose collection errored are skipped here
    (error handling belongs to the caller's error verdict).
    """
    failures = []
    for name in case_names:
        for side, bundle in (("native", natives), ("gems", gems)):
            item = bundle.get(name)
            if not isinstance(item, dict) or item.get("status") != "ok":
                continue
            if item.get("returns_input") is not True:
                failures.append(f"{side}:{name}:returns-input-not-true")
    return (not failures), failures

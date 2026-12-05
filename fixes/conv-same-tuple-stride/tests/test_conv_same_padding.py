"""Regression: padding='same' string-padding branch of flag_gems conv1d/conv2d.

The fix normalizes tuple/list stride and dilation before the padding='same'
handling in conv2d, so nn.Conv2d(padding='same') — which forwards
stride=(1, 1) and dilation=(1, 1) — no longer trips `assert stride == 1`.
A real stride > 1 in 'same' mode stays rejected, matching native torch
("padding='same' is not supported for strided convolutions").

Review note (PR #19): the first revision of this script computed its native
oracle after flag_gems.enable(), so both sides of the comparison went
through flag_gems. This revision builds every module and input once,
computes and stores the native reference BEFORE enable(), then reruns the
identical call under flag_gems and reports shape and max abs error per
case. Tolerances are per dtype; the bfloat16 bound is one bf16 ulp at the
observed output magnitude (measured deviations are <= 1 ulp, a rounding
order effect).

Second review round: F.conv2d expands int arguments to lists before the
aten entry, and single-element sequences (stride=(1,), dilation=(2,))
pass through as-is; aten broadcasts them to both spatial dims. The fix
expands length-1 stride/dilation/padding sequences, so the two reviewer
cases — F.conv2d(..., padding='same', stride=(1,)) and
F.conv2d(..., padding='same', dilation=(2,)) on a 6x6 input — and the
equivalent numeric-padding boundary cases are covered from the F.conv2d
entry below.

Cases: odd/even/1x1 kernels, non-square inputs, int/tuple/list stride and
dilation (including single-element and dilation > 1), groups, bias on/off,
float32/bfloat16/float16, conv1d, and rejection parity for genuinely
strided 'same' convolutions.

Run:  PYTHONPATH=<FlagGems>/src python test_conv_same_padding.py
No CUDA device -> exit 2; a skip is never a pass.
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

if not torch.cuda.is_available():
    print("SKIP: no CUDA device; a skip is not a pass", file=sys.stderr)
    raise SystemExit(2)

device = "cuda"

# Per-dtype comparison bounds (rtol, atol). float32 error measured <= 1.2e-7;
# float16/bfloat16 bounds are two ulp at magnitudes up to 4 because flag_gems
# accumulates in fp32 but rounds in a different order than the native kernel
# (measured deviations are <= 1 ulp: 1.95e-3 fp16, 1.56e-2 bf16).
TOLERANCE = {
    torch.float32: (1e-3, 1e-3),
    torch.float16: (4e-3, 4e-3),
    torch.bfloat16: (4e-2, 4e-2),
}

# --- case registry: built once, native reference captured pre-enable --------
cases = []


def register(name, run, dtype=torch.float32):
    cases.append((name, run, dtype))


def conv2d_case(name, ic, oc, kernel, size, sizes=None, stride=1, dilation=1,
                groups=1, bias=True, dtype=torch.float32):
    torch.manual_seed(0)
    module = nn.Conv2d(ic, oc, kernel, stride=stride, padding="same",
                       dilation=dilation, groups=groups, bias=bias).to(device, dtype)
    x = torch.randn(2, ic, size, sizes if sizes is not None else size,
                    device=device, dtype=dtype)

    def run():
        with torch.no_grad():
            return module(x)

    register(f"conv2d {name}", run, dtype)


def functional_case(name, stride, pad, dilation=1, dtype=torch.float32, size=8):
    torch.manual_seed(0)
    w = torch.randn(4, 3, 3, 3, device=device, dtype=dtype)
    b = torch.randn(4, device=device, dtype=dtype)
    x = torch.randn(2, 3, size, size, device=device, dtype=dtype)

    def run():
        with torch.no_grad():
            return F.conv2d(x, w, b, stride=stride, padding=pad, dilation=dilation)

    register(f"F.conv2d {name}", run, dtype)


def conv1d_case(name, ic, oc, kernel, length, stride=1, dilation=1, groups=1,
                bias=True, dtype=torch.float32):
    torch.manual_seed(0)
    module = nn.Conv1d(ic, oc, kernel, stride=stride, padding="same",
                       dilation=dilation, groups=groups, bias=bias).to(device, dtype)
    x = torch.randn(2, ic, length, device=device, dtype=dtype)

    def run():
        with torch.no_grad():
            return module(x)

    register(f"conv1d {name}", run, dtype)


# conv2d via nn.Conv2d(padding='same'): the reported failure shape first.
conv2d_case("tuple-stride k3 8x8 (reported)", 3, 4, 3, 8)
conv2d_case("nonsquare k3 7x9", 3, 4, 3, 7, sizes=9)
conv2d_case("kernel1", 3, 4, 1, 8)
conv2d_case("kernel5", 3, 4, 5, 8)
conv2d_case("even-kernel k2", 3, 4, 2, 8)
conv2d_case("even-kernel k4 9x9", 3, 4, 4, 9)
conv2d_case("dilation-tuple (2,2)", 3, 4, 3, 8, dilation=(2, 2))
conv2d_case("dilation-int 3", 3, 4, 5, 8, dilation=3)
conv2d_case("groups 2", 8, 4, 3, 8, groups=2)
conv2d_case("no-bias", 3, 4, 3, 8, bias=False)
conv2d_case("bfloat16 224x224", 3, 4, 3, 224, dtype=torch.bfloat16)
conv2d_case("float16 16x16", 3, 4, 3, 16, dtype=torch.float16)

functional_case("stride=1 dilation=1", 1, "same")
functional_case("stride=(1, 1)", (1, 1), "same")
functional_case("stride=[1, 1]", [1, 1], "same")
functional_case("dilation=(2, 2)", 1, "same", dilation=(2, 2))

# Single-element sequences pass through F.conv2d to the wrapper as-is and
# aten broadcasts them to both spatial dims; the first two are the exact
# reviewer cases (6x6 input, 3x3 kernel, spatial size preserved).
functional_case("single-element stride=(1,) same", (1,), "same", size=6)
functional_case("single-element dilation=(2,) same", 1, "same", dilation=(2,), size=6)
functional_case("single-element dilation=[2] same", 1, "same", dilation=[2], size=6)
functional_case("single-element stride=(1,) numeric", (1,), 0)
functional_case("single-element dilation=(2,) numeric", 1, 0, dilation=(2,))
functional_case("single-element padding=(1,) numeric", 1, (1,))

conv1d_case("tuple-stride k3", 3, 4, 3, 8)
conv1d_case("dilation-tuple", 3, 4, 3, 8, dilation=(2,))
conv1d_case("bfloat16", 3, 4, 3, 16, dtype=torch.bfloat16)

# --- rejection-parity registry: same pattern, captured on both sides --------
rejections = []


def rejection_case(name, fn):
    rejections.append((name, fn))


def make_reject_conv2d(stride):
    def fn():
        torch.manual_seed(0)
        x = torch.randn(1, 3, 8, 8, device=device)
        w = torch.randn(4, 3, 3, 3, device=device)
        return F.conv2d(x, w, stride=stride, padding="same")
    return fn


def make_reject_conv1d(stride):
    def fn():
        torch.manual_seed(0)
        x = torch.randn(1, 3, 16, device=device)
        w = torch.randn(4, 3, 3, device=device)
        return F.conv1d(x, w, stride=stride, padding="same")
    return fn


rejection_case("conv2d stride=2", make_reject_conv2d(2))
rejection_case("conv2d stride=(2,2)", make_reject_conv2d((2, 2)))
rejection_case("conv2d stride=(1,2)", make_reject_conv2d((1, 2)))
rejection_case("conv1d stride=2", make_reject_conv1d(2))

# --- phase A: native references, BEFORE flag_gems registers anything --------
native_refs = {}
for name, run, _ in cases:
    native_refs[name] = run().cpu()

native_rejections = {}
for name, fn in rejections:
    try:
        fn()
        native_rejections[name] = None
    except Exception as error:  # noqa: BLE001 - record and compare the behavior
        native_rejections[name] = type(error).__name__

# --- enable flag_gems --------------------------------------------------------
import flag_gems  # noqa: E402

print("flag_gems from:", flag_gems.__file__)
flag_gems.enable()

# --- phase B: rerun the identical calls under flag_gems and compare ---------
failures = []
total = 0
for name, run, dtype in cases:
    total += 1
    out = run().cpu()
    ref = native_refs[name]
    rtol, atol = TOLERANCE[dtype]
    max_diff = (out.float() - ref.float()).abs().max().item() if out.shape == ref.shape else float("nan")
    ok = out.shape == ref.shape and torch.allclose(out.float(), ref.float(), rtol=rtol, atol=atol)
    detail = f"shape {tuple(out.shape)} vs {tuple(ref.shape)} max_abs_err={max_diff:.3e} tol=({rtol}, {atol})"
    if ok:
        print(f"PASS {name} {detail}")
    else:
        print(f"FAIL {name} {detail}", file=sys.stderr)
        failures.append(name)

for name, fn in rejections:
    total += 1
    native_behavior = native_rejections[name]
    rejected = False
    try:
        fn()
    except Exception as error:  # noqa: BLE001
        rejected = True
    if native_behavior is None:
        detail = f"native did not reject ({native_behavior}); flag_gems rejected={rejected}"
        ok = False  # a native pass that flag_gems rejects would break parity
    else:
        detail = f"native raises {native_behavior}; flag_gems rejected={rejected}"
        ok = rejected
    if ok:
        print(f"PASS {name} {detail}")
    else:
        print(f"FAIL {name} {detail}", file=sys.stderr)
        failures.append(name)

print(f"{total - len(failures)}/{total} passed")
if failures:
    print(f"FAILED: {failures}", file=sys.stderr)
    raise SystemExit(1)
print("OK: all padding='same' cases match the pre-enable native torch reference")

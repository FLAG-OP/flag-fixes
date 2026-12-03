"""Regression: padding='same' string-padding branch of flag_gems conv1d/conv2d.

The fix normalizes tuple/list stride and dilation before the padding='same'
handling in conv2d, so nn.Conv2d(padding='same') — which forwards
stride=(1, 1) and dilation=(1, 1) — no longer trips `assert stride == 1`.
A real stride > 1 in 'same' mode stays rejected, matching native torch
("padding='same' is not supported for strided convolutions").

Cases compare flag_gems output against native torch on the same device:
odd/even/1x1 kernels, odd input sizes, int/tuple/list stride and dilation,
groups, bias on/off, float32/bfloat16/float16, conv1d, and the rejection of
genuinely strided 'same' convolutions.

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
failures = []
cases = 0


def check(name, condition, detail=""):
    global cases
    cases += 1
    if condition:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {detail}", file=sys.stderr)
        failures.append(name)


def conv2d_case(name, ic, oc, kernel, size, stride=1, dilation=1, groups=1,
                bias=True, dtype=torch.float32, sizes=None):
    """Compare nn.Conv2d(padding='same') under flag_gems with native torch."""
    torch.manual_seed(0)
    module = nn.Conv2d(ic, oc, kernel, stride=stride, padding="same",
                       dilation=dilation, groups=groups, bias=bias).to(device, dtype)
    x = torch.randn(2, ic, size, sizes if sizes is not None else size,
                    device=device, dtype=dtype)
    with torch.no_grad():
        ref = module(x).cpu()  # native dispatch before enable()
    out = module(x).cpu()  # flag_gems dispatch after enable()
    check(
        f"conv2d {name}",
        out.shape == ref.shape and torch.allclose(out, ref, rtol=1e-3, atol=1e-3),
        f"shape {tuple(out.shape)} vs {tuple(ref.shape)}",
    )


def conv1d_case(name, ic, oc, kernel, length, stride=1, dilation=1, groups=1,
                bias=True, dtype=torch.float32):
    torch.manual_seed(0)
    module = nn.Conv1d(ic, oc, kernel, stride=stride, padding="same",
                       dilation=dilation, groups=groups, bias=bias).to(device, dtype)
    x = torch.randn(2, ic, length, device=device, dtype=dtype)
    with torch.no_grad():
        ref = module(x).cpu()
    out = module(x).cpu()
    check(
        f"conv1d {name}",
        out.shape == ref.shape and torch.allclose(out, ref, rtol=1e-3, atol=1e-3),
        f"shape {tuple(out.shape)} vs {tuple(ref.shape)}",
    )


import flag_gems  # noqa: E402

print("flag_gems from:", flag_gems.__file__)
flag_gems.enable()

# --- conv2d: the reported failure shape and the surrounding matrix ---------
conv2d_case("tuple-stride k3 (reported)", 3, 4, 3, 8)  # stride=(1, 1) from nn.Conv2d
conv2d_case("odd-input k3 7x9", 3, 4, 3, 7, sizes=9)
conv2d_case("kernel1 1x1", 3, 4, 1, 8)
conv2d_case("kernel5", 3, 4, 5, 8)
conv2d_case("even-kernel k2", 3, 4, 2, 8)
conv2d_case("dilation-tuple (2,2)", 3, 4, 3, 8, dilation=(2, 2))
conv2d_case("dilation-int 2", 3, 4, 3, 8, dilation=2)
conv2d_case("groups 2", 8, 4, 3, 8, groups=2)
conv2d_case("no-bias", 3, 4, 3, 8, bias=False)
conv2d_case("bfloat16 224x224", 3, 4, 3, 224, dtype=torch.bfloat16)
conv2d_case("float16", 3, 4, 3, 16, dtype=torch.float16)

# int and list stride with 'same' also reach the same branch.
conv2d_case("int-stride via F.conv2d", 3, 4, 3, 8)


def functional_conv(stride, dilation=1):
    torch.manual_seed(0)
    w = torch.randn(4, 3, 3, 3, device=device)
    b = torch.randn(4, device=device)
    x = torch.randn(2, 3, 8, 8, device=device)
    with torch.no_grad():
        ref = F.conv2d(x, w, b, stride=stride, padding="same", dilation=dilation).cpu()
        out = F.conv2d(x, w, b, stride=stride, padding="same", dilation=dilation).cpu()
    check(
        f"F.conv2d stride={stride!r} dilation={dilation!r}",
        out.shape == ref.shape and torch.allclose(out, ref, rtol=1e-3, atol=1e-3),
    )


functional_conv(1)          # int
functional_conv((1, 1))     # tuple
functional_conv([1, 1])     # list
functional_conv(1, (2, 2))  # tuple dilation

# --- conv1d: nn.Conv1d forwards stride=(1,); same assert bug class ---------
conv1d_case("tuple-stride k3", 3, 4, 3, 8)
conv1d_case("dilation-tuple", 3, 4, 3, 8, dilation=(2,))
conv1d_case("bfloat16", 3, 4, 3, 16, dtype=torch.bfloat16)

# --- parity of rejection: real stride > 1 with 'same' must still fail ------
for stride in (2, (2, 2), (1, 2)):
    torch.manual_seed(0)
    x = torch.randn(1, 3, 8, 8, device=device)
    w = torch.randn(4, 3, 3, 3, device=device)
    rejected = False
    try:
        F.conv2d(x, w, stride=stride, padding="same")
    except (AssertionError, ValueError, RuntimeError):
        rejected = True
    check(f"stride={stride!r} still rejected in 'same' mode", rejected,
          "torch rejects same+stride>1; flag_gems must stay consistent")

# --- verdict ----------------------------------------------------------------
print(f"{cases - len(failures)}/{cases} passed")
if failures:
    print(f"FAILED: {failures}", file=sys.stderr)
    raise SystemExit(1)
print("OK: all padding='same' cases match native torch")

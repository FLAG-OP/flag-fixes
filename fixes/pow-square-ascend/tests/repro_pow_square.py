# Reproduction for FLAG-OP/flag-fixes issue #26 / problem30:
# Ascend 910C FP32 pow.Tensor_Scalar(x, 2) routed through the generic CANN
# libdevice pow (__hmf_powf) introduces 1-14 ULP deviation on inputs whose
# square is exactly representable in FP32, while A100/910C native and plain
# multiplication return the exact product.
#
# Run twice with PYTHONPATH pointing at the FlagGems source tree:
#   before = pristine _ascend/ops/pow.py  (sha256 6d919451a2abef5e9...)
#   after  = pow-square-ascend patched    (see fixes/pow-square-ascend)
#
# Data provenance: fixed deterministic BF16-derived input with the original
# first-layer sample embedded at flat index 2331 (issue statement). The
# original sealed tensors were not re-run here; see reports/validation.md.

import json
import sys

import torch
import torch_npu  # noqa: F401

rng = torch.Generator().manual_seed(30)
x = (torch.randn((1, 256, 1024), generator=rng) / 64).bfloat16().float()
x.flatten()[2331] = -0.0002288818359375
ref = (x.double() * x.double()).float()
probe_bit = ref.flatten()[2331].view(torch.int32).item()
assert probe_bit == 0x33610000, f"reference probe mismatch: {probe_bit:#x}"

device_x = x.to("npu")
exponents = (2, 2.0)


def ulp_stats(result):
    y = result.cpu().contiguous()
    assert y.dtype == ref.dtype and y.shape == ref.shape
    assert torch.isfinite(y).all() and (y >= 0).all()
    bits = y.view(torch.int32).long()
    ref_bits = ref.view(torch.int32).long()
    ulp = (bits - ref_bits).abs()
    exact = (ulp == 0).sum().item()
    total = ulp.numel()
    dist = {
        "exact": exact,
        "mismatch": total - exact,
        "mismatch_ratio": (total - exact) / total,
        "max_ulp": ulp.max().item(),
        "ulp_1": ((ulp >= 1) & (ulp <= 1)).sum().item(),
        "ulp_2_4": ((ulp >= 2) & (ulp <= 4)).sum().item(),
        "ulp_5_14": ((ulp >= 5) & (ulp <= 14)).sum().item(),
        "ulp_gt_14": (ulp > 14).sum().item(),
        "probe_bit": hex(bits.flatten()[2331].item()),
        "max_abs_diff": (y - ref).abs().max().item(),
        "max_rel_diff": (((y - ref).abs() / ref.clamp_min(torch.finfo(torch.float32).tiny)).max().item()),
    }
    return dist


results = {}

check = lambda label, result: results.setdefault(label, ulp_stats(result))  # noqa: E731

check("mul", device_x * device_x)
check("square", torch.square(device_x))
for exponent in exponents:
    check(f"native pow {exponent!r}", torch.pow(device_x, exponent))

import flag_gems  # noqa: E402

flag_gems.only_enable(include=["pow_tensor_scalar"])
for exponent in exponents:
    check(f"flaggems pow {exponent!r}", torch.pow(device_x, exponent))

from torch.profiler import ProfilerActivity, profile  # noqa: E402

routing = {}
for label, exponent in (("exp=2", 2), ("exp=3", 3)):
    torch.pow(device_x, exponent)  # compile outside the profiler window
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        torch.pow(device_x, exponent)
    routing[label] = sorted(
        {
            e.name
            for e in prof.events()
            if "kernel_rank" in e.name or e.name.startswith(("pow_func", "pow2_"))
        }
    )
    print(f"routing {label}: {routing[label]}")

ok = True
for name in ("mul", "square", "native pow 2", "native pow 2.0"):
    st = results[name]
    if st["mismatch"] != 0 or st["max_ulp"] != 0:
        print(f"UNEXPECTED {name}: {st}")
        ok = False
for name in ("flaggems pow 2", "flaggems pow 2.0"):
    st = results[name]
    print(
        f"{name}: mismatch={st['mismatch']}/{262144} max_ulp={st['max_ulp']} "
        f"probe={st['probe_bit']} max_abs={st['max_abs_diff']:.6e} max_rel={st['max_rel_diff']:.6e}"
    )

print(json.dumps({"ulp_stats": results, "routing": routing}, indent=2))
after = results["flaggems pow 2"]["mismatch"] == 0 and results["flaggems pow 2"]["max_ulp"] == 0
print("VERDICT:", "PASS (bitwise aligned)" if after else "FAIL (deviation present)", flush=True)
sys.exit(0 if after else 1)

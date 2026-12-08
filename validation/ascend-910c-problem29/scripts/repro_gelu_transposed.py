"""Minimal repro: FlagGems gelu on a TRANSPOSED (column-major) NPU input returns
wrong output on ascend 910C (F-5, review round 1 follow-up).

Evidence shape (measured 2026-12-08, FlagGems c107b318):
  - native torch_npu F.gelu on the same transposed tensor is correct;
  - FlagGems (enable + F.gelu) max|out - native| ~= 4.0 on [64,128] fp32 with
    the output being close to a PERMUTATION of the correct values
    (sorted-multiset diff ~5e-4), i.e. the pointwise kernel misorders the
    strided reads/writes rather than computing a different function;
  - a sliced input (stride (N,2)) is correct, and backward gradients on the
    transposed input match native — the defect is the FORWARD kernel on
    stride(1, N) (column-major) inputs;
  - identical in the baseline tree and the wt-fix candidate tree, so it is
    independent of the wt fix set — dispatch/pointwise layer hand-over item.

Usage: PYTHONPATH=<FlagGems tree>/src python3 repro_gelu_transposed.py
Exit 0 if the mismatch reproduces (bug present), 1 otherwise.
Writes one JSON line to stdout.
"""
import json
import sys

import torch
import torch.nn.functional as F

torch.manual_seed(0)
g = torch.Generator(device="cpu").manual_seed(7)
x = (torch.randn(64, 128, generator=g)).to("npu")
xt = x.t().contiguous().t()  # stride (1, 64): column-major

y_native_t = F.gelu(xt)
y_native_c = F.gelu(x)
torch.npu.synchronize()
# native gradient on the transposed input, BEFORE enable (control)
xt_native_grad = xt.detach().requires_grad_(True)
F.gelu(xt_native_grad).sum().backward()
torch.npu.synchronize()
native_grad = xt_native_grad.grad.detach().clone()

import flag_gems  # noqa: E402
flag_gems.enable()
y_gem_t = F.gelu(xt)
xt_gem_grad = xt.detach().requires_grad_(True)
F.gelu(xt_gem_grad).sum().backward()
torch.npu.synchronize()

diff = float((y_gem_t - y_native_t).abs().max())
sorted_diff = float((torch.sort(y_gem_t.flatten()).values - torch.sort(y_native_t.flatten()).values).abs().max())
grad_diff = float((xt_gem_grad.grad - native_grad).abs().max())

out = {
    "case": "gelu|float32|transposed",
    "input_stride": list(xt.stride()),
    "native_transposed_vs_contig_max_diff": float((y_native_c - y_native_t).abs().max()),
    "gems_transposed_vs_native_max_diff": diff,
    "sorted_multiset_diff": sorted_diff,
    "reproduced": diff > 1e-3,
    "flag_gems": flag_gems.__file__,
    "torch_npu": __import__("torch_npu").__version__,
    "gem_vs_native_grad_max_diff_transposed": grad_diff,
    "grad_note": "backward on the transposed input stays order-correct with a small numerical diff (<=8.7e-4 on this case; the 126-case matrix shows no strided grad-gate violations) — the defect is forward-side",
}
print(json.dumps(out))
sys.exit(0 if out["reproduced"] else 1)

"""Repro: torch.nn.Conv2d(padding='same') crashes in flag_gems conv2d.

kakaobrain/align-base (transformers AlignVision / EfficientNet) creates its
convolutions as nn.Conv2d(..., padding="same"). nn.Conv2d forwards its tuple
attributes, so the wrapper receives stride=(1, 1) and dilation=(1, 1) with the
string padding='same'. The pre-fix wrapper asserted `stride == 1` against the
raw argument, so the tuple (1, 1) failed the assert even though every element
is 1:

    File ".../flag_gems/ops/conv2d.py", line 669, in conv2d
    assert stride == 1, "Doesn't support any stride values other than 1 ..."
    AssertionError: Doesn't support any stride values other than 1 ...
    -> Failed: ... (x-benchmark run_model.py --models kakaobrain/align-base,
       2026-09-01 live)

Pre-fix  : AssertionError (non-zero exit).
Post-fix : per-dimension check; output matches native torch (exit 0).

Run:  PYTHONPATH=<FlagGems>/src python repro_conv2d_same_stride.py
No CUDA device -> exit 2; a skip is never a pass.
"""
import sys

import torch

if not torch.cuda.is_available():
    print("SKIP: no CUDA device; a skip is not a pass", file=sys.stderr)
    raise SystemExit(2)

device = "cuda"

# The exact call shape reported by the benchmark: nn.Conv2d with string
# padding='same' (unit stride, tuple attributes).
module = torch.nn.Conv2d(3, 4, kernel_size=3, padding="same").to(device)
x = torch.randn(1, 3, 8, 8, device=device)

# Native oracle, computed before FlagGems registers anything.
with torch.no_grad():
    ref = module(x).cpu()

import flag_gems  # noqa: E402

print("flag_gems from:", flag_gems.__file__)
flag_gems.enable()

try:
    with torch.no_grad():
        out = module(x)
except AssertionError as error:
    print("ISSUE REPRODUCED (nn.Conv2d padding='same'):", error, file=sys.stderr)
    raise SystemExit(1)

out = out.cpu()
max_diff = (out - ref).abs().max().item()
print(f"out {tuple(out.shape)} max_diff={max_diff:.3e}")
assert out.shape == ref.shape, f"shape {out.shape} != native {ref.shape}"
assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3), "output diverges from native torch"
print("OK: nn.Conv2d(padding='same') with tuple stride (1, 1) runs under flag_gems")

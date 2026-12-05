"""Caller-level e2e: the align-base vision encoder (EfficientNet) under flag_gems.

kakaobrain/align-base is the model reported by x-benchmark (problem.md,
2026-09-01 live). Its vision tower (transformers AlignVisionModel, EfficientNet
family) builds every block convolution as nn.Conv2d(..., padding='same'), so
before the fix every forward crashed in flag_gems conv2d with
"Doesn't support any stride values other than 1 ...".

This test builds AlignVisionModel from AlignVisionConfig with random weights
(no download), runs one forward with native torch as the oracle, then with
flag_gems enabled, and compares.

Run:  PYTHONPATH=<FlagGems>/src python test_conv_callers.py
Missing transformers -> exit 2; no CUDA device -> exit 2; a skip is never a pass.
"""
import sys

import torch

try:
    from transformers import AlignVisionConfig
    from transformers.models.align.modeling_align import AlignVisionModel
except ImportError:
    print("MISSING DEPENDENCY: transformers is required for the caller test",
          file=sys.stderr)
    raise SystemExit(2)

if not torch.cuda.is_available():
    print("SKIP: no CUDA device; a skip is not a pass", file=sys.stderr)
    raise SystemExit(2)

device = "cuda"
torch.manual_seed(42)

config = AlignVisionConfig()
model = AlignVisionModel(config).to(device).eval()
x = torch.randn(2, 3, 224, 224, device=device)

# Native oracle, computed before FlagGems registers anything.
with torch.no_grad():
    ref = model(x).pooler_output.cpu()

import flag_gems  # noqa: E402

print("flag_gems from:", flag_gems.__file__)
flag_gems.enable()

try:
    with torch.no_grad():
        out = model(x).pooler_output.cpu()
except AssertionError as error:
    print("CALLER REPRODUCED (AlignVision forward):", error, file=sys.stderr)
    raise SystemExit(1)

max_diff = (out - ref).abs().max().item()
rel = max_diff / ref.abs().max().item()
print(f"pooler_output {tuple(out.shape)} max_diff={max_diff:.3e} rel={rel:.3e}")
assert out.shape == ref.shape
assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3), "output diverges from native torch"
print("OK: AlignVisionModel (align-base vision tower) forward matches native torch")

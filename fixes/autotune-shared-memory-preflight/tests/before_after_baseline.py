"""Before/after baseline for the shared-memory preflight (review goals).

Runs ONE fixed workload — attention (1, 16, 77, 80) fp32 causal, the
MetaCLIP-2 Huge故障 shape — and prints marker lines that the caller tees
into a log file.  The log is parsed into the structured before/after
summary (same shape, same candidate configs, same device limit):

- before (unpatched baseline 0d95c209): every candidate is benchmarked;
  over-limit candidates are LAUNCHED and rejected by the driver with
  ``Autotuning failed with out of resource: shared memory, Required: N,
  Hardware limit: M`` (current driver 1.5.1 behaviour — the formal
  software baseline; NOT the old-driver HGGC illegal-memory access).
- after (patched): over-limit candidates are skipped before launch
  (``Skip autotuning config ...``); the legal candidate is benchmarked
  and used for the final launch.

Exit codes: 0 ok, 1 assertion/workload failure, 2 environment missing
(no triton/flag_gems/device) — distinguishable for `verify`.
"""

import os
import sys

import faulthandler

# Never hang a verification run: dump all thread tracebacks and exit if
# the workload stalls (device/runtime issues surface as silent polls).
# PPU ppu-llc may legitimately spend several minutes per fp32 artifact,
# so the stall budget is generous.
faulthandler.dump_traceback_later(3300, exit=True)

os.environ.setdefault("TRITON_PRINT_AUTOTUNING", "1")

try:
    import torch
    import triton
except Exception as exc:  # environment without triton/torch
    print(f"SKIP: triton/torch unavailable: {exc}", flush=True)
    sys.exit(2)

try:
    import flag_gems
    import importlib

    libentry = importlib.import_module("flag_gems.utils.libentry")
except Exception as exc:  # environment without flag_gems
    print(f"SKIP: flag_gems unavailable: {exc}", flush=True)
    sys.exit(2)

if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
    print("SKIP: no CUDA/PPU device available", flush=True)
    sys.exit(2)

patched = hasattr(libentry.LibTuner, "_exceeds_device_shared_memory")
props = triton.runtime.driver.active.utils.get_device_properties(
    triton.runtime.driver.active.get_current_device()
)
max_shared = props.get("max_shared_mem", 0)

print(f"BASELINE patched={patched}", flush=True)
print(f"BASELINE flaggems={flag_gems.__version__}", flush=True)
print(f"BASELINE device={torch.cuda.get_device_name(0)} max_shared_mem={max_shared}", flush=True)
print(f"BASELINE shape=(1, 16, 77, 80) dtype=float32 causal=True", flush=True)

flag_gems.enable()
torch.set_default_device("cuda:0")
torch.manual_seed(0)

# The failing shape: MetaCLIP-2 Huge text tower, head_dim=80, S=77.
qkv = torch.randn(1, 77, 3, 16, 80)
q, k, v = (t.permute(0, 2, 1, 3) for t in (qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]))

out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
torch.cuda.synchronize()

ref = torch.nn.functional.scaled_dot_product_attention(
    q.cpu(), k.cpu(), v.cpu(), is_causal=True
)
diff = (out.cpu() - ref).abs().max().item()
finite = bool(torch.isfinite(out).all().item())

print(f"BASELINE attn forward_ok={finite} max_diff_vs_cpu={diff:.3e}", flush=True)

# mm (the #9402 cold-autotune scenario): 257x1280x3840 fp32 — its
# mm_kernel_general candidates compile to 294912-byte artifacts.
x2 = torch.randn(257, 1280)
w2 = torch.randn(3840, 1280)
out2 = torch.matmul(x2, w2.t())
torch.cuda.synchronize()
ref2 = (x2.cpu() @ w2.cpu().t())
diff2 = (out2.cpu() - ref2).abs().max().item()
finite2 = bool(torch.isfinite(out2).all().item())
print(f"BASELINE mm forward_ok={finite2} max_diff_vs_cpu={diff2:.3e}", flush=True)

print("BASELINE DONE", flush=True)
sys.exit(0 if (finite and finite2) else 1)

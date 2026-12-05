"""PPU repro/regression for the autotune shared-memory preflight fix.

Failure being covered (x-benchmark, facebook/metaclip-2-worldwide-huge-quickgelu,
PPU ZW810E / HGGC 13.0, CUDA_LAUNCH_BLOCKING=1):

    File "triton/backends/ppu/driver.py", line 660, in __call__
    RuntimeError: Triton Error [HGGC]: an illegal memory access was encountered

Root cause: the MetaCLIP-2 Huge ViT-H/14 attention has head_dim=80, which
dispatches to FlagGems `_scaled_dot_product_efficient_attention` (`_attn_fwd`
with HEAD_DIM padded to 128).  Several autotune configs of that kernel
(BLOCK_M=128, BLOCK_N=128, num_warps=8, num_stages>=2) compile to 393216 /
524288 bytes of shared memory, above the 262144-byte device limit.  Whether
launching such a kernel fails cleanly (`OutOfResources`) or corrupts memory
(`Triton Error [HGGC]: an illegal memory access`) depends on the driver
version, so FlagGems must never launch one.

What this script does: runs the failing shape (non-contiguous q/k/v views,
S=77 text-tower layout, head_dim=80, fp32) through FlagGems sdpa with a
*fresh* FlagGems config cache so the full autotune benchmark runs, then
asserts:

  1. the forward succeeds, output is finite and matches the CPU reference;
  2. if `_attn_fwd` autotuning ran, over-limit configs were skipped
     pre-launch ("Skip autotuning config ... shared memory") instead of
     being launched and rejected by the driver ("Autotuning failed with out
     of resource: shared memory"), and no illegal-memory-access error
     surfaced anywhere.

Expected runtime: with a cold Triton kernel cache each `_attn_fwd` config
compiles for 1-2 minutes (~30-60 min total); with a warm
``TRITON_CACHE_DIR`` it finishes in a few minutes.  Point
``TRITON_CACHE_DIR`` at a reused directory to speed up reruns.

Usage (needs one PPU/CUDA device):
    CUDA_VISIBLE_DEVICES=7 python3 tests/repro_shared_memory_preflight.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time


class _WarningCollector(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.records: list[str] = []

    def emit(self, record):
        self.records.append(record.getMessage())


def main() -> int:
    device = os.environ.get("PREFLIGHT_DEVICE", "cuda:0")
    # Fresh FlagGems config cache => the full autotune benchmark runs.
    os.environ["FLAGGEMS_CACHE_DIR"] = tempfile.mkdtemp(prefix="flaggems_preflight_")
    os.environ.setdefault("TRITON_PRINT_AUTOTUNING", "1")

    import torch

    if not torch.cuda.is_available():
        # Distinguishable nonzero exit: the repository `verify` judges by
        # exit code, so a missing device must not look like a pass.
        print("SKIP: no CUDA/PPU device available")
        return 2

    import flag_gems

    flag_gems.enable()
    torch.set_default_device(device)
    torch.manual_seed(0)

    collector = _WarningCollector()
    logging.getLogger().addHandler(collector)

    B, H, S, D = 1, 16, 77, 80
    print(f"[{time.strftime('%H:%M:%S')}] repro: B={B} H={H} S={S} D={D} fp32 "
          f"non-contiguous views + causal", flush=True)
    # Real-model layout: q/k/v are non-contiguous permuted views of one
    # packed qkv tensor (MetaClip2 text tower, KV seq len 77).
    qkv = torch.randn(B, S, 3, H, D)
    q, k, v = (t.permute(0, 2, 1, 3) for t in (qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]))

    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.cpu(), k.cpu(), v.cpu(), is_causal=True
    )
    max_diff = (out.cpu() - ref).abs().max().item()
    finite = bool(torch.isfinite(out).all().item())
    print(f"[{time.strftime('%H:%M:%S')}] sdpa ok shape={tuple(out.shape)} "
          f"finite={finite} max|diff|_vs_cpu={max_diff:.3e}", flush=True)

    summary = {
        "shape": [B, H, S, D],
        "dtype": "float32",
        "forward_ok": finite,
        "max_diff_vs_cpu": max_diff,
        "skip_warnings": [m for m in collector.records if "Skip autotuning config" in m],
    }
    failed = False
    if not finite or max_diff > 1e-4:
        print(f"FAIL: forward incorrect (finite={finite}, max|diff|={max_diff:.3e})")
        failed = True

    log_text = "\n".join(collector.records)
    if "illegal memory access" in log_text:
        print("FAIL: illegal memory access surfaced during autotuning")
        failed = True
    # The S=77/D=80/fp32 specialization is known to contain over-limit
    # autotune configs (393216/524288-byte shared memory), so with a fresh
    # config cache the preflight guard must fire at least once.  On a
    # pre-fix tree those configs are launched and only rejected by the
    # driver, so this assertion is the fix's regression discriminator.
    if not summary["skip_warnings"]:
        print("FAIL: no shared-memory preflight skip recorded; the guard did "
              "not engage for a specialization known to contain over-limit "
              "autotune configs")
        failed = True

    print(json.dumps(
        {k: (v if k != "skip_warnings" else len(v)) for k, v in summary.items()},
        indent=1,
    ))
    for message in summary["skip_warnings"]:
        print(message)

    if failed:
        return 1
    print("PREFLIGHT REPRO PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

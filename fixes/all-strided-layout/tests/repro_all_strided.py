#!/usr/bin/env python3
"""problem19 minimal repro: strided last-column all()/any() under flag_gems.

Mirrors the problem.md session verbatim and exits 0 only when the strided
results match the CPU reference. Exit 2 means a dependency or device is
missing (a skip is not a pass); exit 1 means a real mismatch.
"""

import sys

import torch

try:
    import flag_gems
except ImportError:
    print("MISSING DEPENDENCY: flag_gems (set PYTHONPATH to the FlagGems source root)")
    sys.exit(2)

if not torch.cuda.is_available():
    print("MISSING DEVICE: strided Triton reduction needs a CUDA-compatible device")
    sys.exit(2)

flag_gems.enable()
torch.set_default_device("cuda:0")  # same device selection as the harness

m = torch.zeros(2, 60)
m[:, -1] = 1

col_all = bool(m[:, -1].all())
cpu_all = bool(m[:, -1].cpu().all())
contig_all = bool(m[:, -1].contiguous().all())

print("col .all():", col_all)
print("cpu .all():", cpu_all)
print("contig .all():", contig_all)
print("col contiguous =", m[:, -1].is_contiguous(), "| device", m.device)

# Same defect on the twin no-dim entry point.
t = torch.zeros(60, 2)
t[59, 0] = 1
col_any = bool(t[:, 0].any())
cpu_any = bool(t[:, 0].cpu().any())
print("strided any():", col_any, "(cpu", cpu_any, ")")

ok = col_all == cpu_all == contig_all and col_any == cpu_any
print("REPRO", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)

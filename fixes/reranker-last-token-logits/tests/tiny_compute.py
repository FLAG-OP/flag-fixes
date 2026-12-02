"""Smallest single-card compute check: one allocation, a matmul loop, one sync (diagnostic, not a validation command).

usage: tiny_compute.py [iters]        (default 300; about 50 MiB of device memory)
Written on 2026-12-02 to tell faulty cards from healthy ones without any model, FSDP or collective:
on a healthy P800 it finishes in about 0.1 s; a card in the faulty state seen on 2026-12-01/02
(KL_XID_KERNEL_EXCEPTION in the kernel log) never gets past the first sync or the loop, shows
100 % utilisation at about 100 W and is ended by `timeout`. The checksum is 0.000000 by design
(the values decay to zero in bf16 after a few iterations): this checks liveness, not numerics.
"""
import sys
import time

import torch

iters = int(sys.argv[1]) if len(sys.argv) > 1 else 300
dev = torch.device("cuda:0")
torch.cuda.init()
print(f"device {torch.cuda.get_device_name(0)} initialised", flush=True)
a = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
b = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
torch.cuda.synchronize()
print("allocations done, first sync passed", flush=True)
t0 = time.time()
c = a
for _ in range(iters):
    c = torch.nn.functional.relu(c @ b * 1e-3)
torch.cuda.synchronize()
print(f"iters {iters} elapsed {time.time() - t0:.3f}s checksum {c.float().sum().item():.6f} peak_allocated_gib {torch.cuda.max_memory_allocated() / 2**30:.3f}", flush=True)
print("DONE", flush=True)

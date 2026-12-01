"""BKCL collectives on their own: do they complete on this node?

The 8B FSDP2 trainer was seen stuck on a ``bkcl reduce_scatter`` that never finished -- with
one rank on one card, i.e. without any cross-card traffic -- and on the communicator
initialisation of the very first collective with two ranks.  This probe issues the trainer's
collective sizes in a loop and nothing else, so a hang here is the communication library's or
the device's, not the model's, FSDP's or the adapter's.

    torchrun --standalone --nproc_per_node=1 tests/probe_bkcl_collectives.py --iters 50
    torchrun --standalone --nproc_per_node=2 tests/probe_bkcl_collectives.py --iters 50

Each iteration does, per size, an all-gather and a reduce-scatter of bf16 data followed by a
device synchronisation.  A healthy run takes about five seconds; run it under ``timeout`` and
read the watchdog's exit status (124) as "a collective did not complete".  On the node where
this was written (2026-12-01) one rank completed 2 of 39 runs and two ranks 0 of 3; with
``XPU_EVENT_KL3_ENABLE=0`` one rank completed 6 of 6, two ranks still 0 of 6.  Every hang
coincided with a ``KL_XID_KERNEL_EXCEPTION`` line in the kernel log.  The record is
``validation/kunlunxin-p800-reranker-fsdp2/``.

Exit 0  every collective completed
Exit 2  precondition missing (no device, or torch.distributed unavailable)
"""
from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist

# bf16 elements: one transformer block's parameters, the two large leaves, the block's
# gradient reduce-scatter as traced in the trainer, and a few small ones
SIZES = [192_946_432, 218_000_000, 621_236_224, 16_777_216, 4_194_304, 65_536, 4_096, 128]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--verbose", action="store_true", help="print every collective before it is issued")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("SKIP: no device; exit 2")
        return 2
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    device = torch.device("cuda", rank)
    started, pairs = time.time(), 0
    for iteration in range(1, args.iters + 1):
        for size in SIZES:
            shard = size // world
            gathered = torch.empty(size, dtype=torch.bfloat16, device=device)
            local = torch.full((shard,), float(rank + 1), dtype=torch.bfloat16, device=device)
            if args.verbose and rank == 0:
                print(f"all_gather_into_tensor {size} bf16 elements", flush=True)
            dist.all_gather_into_tensor(gathered, local)          # FSDP2 unshard: _allgather_base
            scattered = torch.empty(shard, dtype=torch.bfloat16, device=device)
            if args.verbose and rank == 0:
                print(f"reduce_scatter_tensor {size} bf16 elements", flush=True)
            dist.reduce_scatter_tensor(scattered, gathered, op=dist.ReduceOp.SUM)  # FSDP2 gradient sync
            if args.verbose and rank == 0:
                print("synchronize", flush=True)
            torch.cuda.synchronize()
            del gathered, local, scattered
            pairs += 1
        if rank == 0 and iteration % 20 == 0:
            print(f"{iteration} iterations, {pairs} collective pairs, {time.time() - started:.1f} s", flush=True)
    dist.barrier()
    if rank == 0:
        print(f"DONE {args.iters} iterations ({pairs} collective pairs per rank, world size {world}) in "
              f"{time.time() - started:.1f} s; every collective completed; exit 0", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

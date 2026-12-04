#!/usr/bin/env python3
"""Native collectives on two P800 ranks, with output checks (issue #9 section 5.1).

Runs the three collectives FSDP2 uses -- all_reduce, all_gather_into_tensor (unshard),
reduce_scatter_tensor (gradient sync) -- at the element counts whose all-gathers were seen
stuck in the BGE-M3 FSDP2 runs of 2026-11-17 (6.3M and 132.7M), in bf16 (FSDP2 mixed
precision) and fp32 (fp32 master), a bounded number of iterations, strictly sequential.
Every rank builds every rank's input from a rank-seeded generator, so each rank can compute
the exact expected result and compare. Each rank writes a JSON record (sequence number,
op, shape, bytes, start/end, exit status).

    torchrun --standalone --nproc_per_node=2 probe_xccl_collectives.py --out /path/rank{rank}.json
    XPU_EVENT_KL3_ENABLE=0 torchrun ... (the single-rank mitigation switch; on 2026-12-02 it
    also let two ranks complete, 4/4, where it had not on 2026-12-01, 0/7)

Exit 0  every collective completed and matched its reference
Exit 1  a collective returned a wrong result
Exit 2  precondition missing (no device / torch.distributed unavailable)
A hang is read from ``timeout``'s exit status 124.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist

SIZES_DEFAULT = "6_300_000,132_700_000"      # elements; the stuck all-gathers of the 11-17 runs


_CACHE: dict = {}


def seeded(rank: int, n: int, dtype: torch.dtype, device: torch.device, salt: int) -> torch.Tensor:
    """Every rank can build every rank's input: a CPU generator seeded by (salt, rank), moved to the device."""
    key = (salt, rank, n, dtype)
    if key not in _CACHE:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(1_000_003 * salt + 7919 * (rank + 1))
        _CACHE[key] = torch.randn((n,), generator=gen, dtype=torch.float32).to(dtype).to(device)
        # keep only the current salt's tensors: sizes reach 0.5 GiB each
        for stale in [k for k in _CACHE if k[0] != salt]:
            del _CACHE[stale]
    return _CACHE[key]


def reference(op: str, rank: int, world: int, n: int, dtype, device, salt: int) -> torch.Tensor:
    parts = [seeded(r, n, dtype, device, salt) for r in range(world)]
    if op == "all_reduce":
        return (parts[0].float() + parts[1].float()).to(dtype) if world == 2 else torch.stack([p.float() for p in parts]).sum(0).to(dtype)
    if op == "all_gather":
        return torch.cat(parts)
    if op == "reduce_scatter":
        chunk = n // world
        return (parts[0][rank * chunk:(rank + 1) * chunk].float() + parts[1][rank * chunk:(rank + 1) * chunk].float()).to(dtype)
    raise ValueError(op)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=20, help="iterations per op / size / dtype")
    parser.add_argument("--sizes", default=SIZES_DEFAULT, help="comma list of element counts")
    parser.add_argument("--dtypes", default="bf16,fp32")
    parser.add_argument("--ops", default="all_reduce,all_gather,reduce_scatter")
    parser.add_argument("--out", default=None, help="per-rank JSON record path; '{rank}' is replaced")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not dist.is_available():
        print("SKIP: no device or torch.distributed unavailable; exit 2")
        return 2
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    backend = os.environ.get("PROBE_BACKEND", "nccl")   # the trainer's platform.dist_backend() on P800
    dist.init_process_group(backend=backend, init_method="env://")
    device = torch.device("cuda", rank)
    dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}
    sizes = [int(s.replace("_", "")) for s in args.sizes.split(",") if s]
    ops = [o for o in args.ops.split(",") if o]
    versions = {}
    try:
        import importlib.metadata as md
        for pkg in ("flagcx", "torch", "triton"):
            versions[pkg] = md.version(pkg)
    except Exception as error:  # noqa: BLE001
        versions["error"] = type(error).__name__
    records, mismatches, seq = [], [], 0
    started = time.time()
    for op in ops:
        for size in sizes:
            for dtype_name in args.dtypes.split(","):
                dtype = dtypes[dtype_name]
                shard = size // world
                for iteration in range(1, args.iters + 1):
                    salt = seq + 1
                    if op == "all_gather":
                        local = seeded(rank, shard, dtype, device, salt)
                        out = torch.empty(shard * world, dtype=dtype, device=device)
                    else:
                        inp = seeded(rank, size, dtype, device, salt)
                        out = torch.empty_like(inp) if op == "all_reduce" else torch.empty((shard,), dtype=dtype, device=device)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    if op == "all_reduce":
                        # all_reduce is in place: work on a copy so the cached input that the
                        # reference is built from stays intact (first version compared against a
                        # corrupted reference and reported 40 false mismatches per rank)
                        out = inp.clone()
                        dist.all_reduce(out, op=dist.ReduceOp.SUM)
                    elif op == "all_gather":
                        dist.all_gather_into_tensor(out, local)
                    else:
                        dist.reduce_scatter_tensor(out, inp, op=dist.ReduceOp.SUM)
                    torch.cuda.synchronize()
                    t1 = time.time()
                    ref = reference(op, rank, world, shard if op == "all_gather" else size, dtype, device, salt)
                    diff = (out.float() - ref.float()).abs()
                    max_abs = float(diff.max()) if diff.numel() else 0.0
                    scale = float(ref.float().abs().max()) if ref.numel() else 0.0
                    tol = 0.0 if dtype_name == "fp32" else scale * 2 ** -8    # one bf16 ulp at the largest magnitude
                    ok = bool(torch.isfinite(out.float()).all()) and max_abs <= tol
                    seq += 1
                    records.append({"seq": seq, "op": op, "elements": size, "dtype": dtype_name, "bytes": out.numel() * out.element_size(),
                                    "start": round(t0, 6), "end": round(t1, 6), "max_abs_vs_reference": max_abs, "reference_max_abs": scale,
                                    "tolerance": tol, "ok": ok})
                    if not ok:
                        mismatches.append(records[-1])
                        print(f"MISMATCH rank {rank}: {records[-1]}", flush=True)
                    del out
                print(f"rank {rank}: {op} {size} {dtype_name} x{args.iters} done, {time.time() - started:.1f} s elapsed", flush=True)
    dist.barrier()
    summary = {"rank": rank, "world_size": world, "backend": backend, "versions": versions,
               "XPU_EVENT_KL3_ENABLE": os.environ.get("XPU_EVENT_KL3_ENABLE"), "iters": args.iters,
               "ops": ops, "sizes": sizes, "dtypes": args.dtypes.split(","), "collectives": len(records),
               "mismatches": len(mismatches), "elapsed_s": round(time.time() - started, 3), "records": records}
    if args.out:
        os.makedirs(os.path.dirname(args.out.format(rank=rank)), exist_ok=True)
        json.dump(summary, open(args.out.format(rank=rank), "w"), indent=1)
    if rank == 0:
        print(f"DONE {len(records)} collectives per rank (world size {world}, backend {backend}, "
              f"XPU_EVENT_KL3_ENABLE={os.environ.get('XPU_EVENT_KL3_ENABLE')}) in {time.time() - started:.1f} s; "
              f"mismatches rank0={len(mismatches)}; exit {1 if mismatches else 0}", flush=True)
    dist.destroy_process_group()
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())

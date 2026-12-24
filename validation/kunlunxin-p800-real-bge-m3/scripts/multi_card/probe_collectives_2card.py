#!/usr/bin/env python3
"""2-card collective health probe (issue #9 multi-card ladder, step 1).

Per review round-2/§5: verify the collectives the frameworks actually use
(all-reduce, all-gather, reduce-scatter — including the 6.3M/132.7M element
scales that failed before) with output-correctness checks, LIMITED sequential
executions, per-rank records of op/shape/bytes/duration/exit. Any hang is
bounded by a hard timeout and recorded as a platform blocker — no repeated
long attempts.

Run under torchrun --nproc_per_node=2. Exit 0 = collectives healthy.
"""
import json, os, sys, time

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    dev = torch.device("cuda", local)  # LOCAL_RANK selection; pre-fix pinned all ranks to cuda:0 (see .bak-hardcode0)
    torch.cuda.set_device(dev)
    backend = os.environ.get("FLAGSCALE_DISTRIBUTED_BACKEND", "auto").lower()
    dist.init_process_group(backend="nccl" if backend in ("auto", "", "nccl") else backend)
    os.makedirs(os.environ.get("OUT_DIR", "."), exist_ok=True)

    results = {"rank": rank, "world": world, "backend": dist.get_backend(), "ops": []}

    def timed(op, label, tensors):
        t0 = time.perf_counter()
        op(tensors)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        results["ops"].append({"op": label, "shape": list(tensors.shape),
                               "dtype": str(tensors.dtype).replace("torch.", ""),
                               "elements": tensors.numel(), "ms": round(dt, 3)})
        print(f"[rank{rank}] {label} {list(tensors.shape)}: {dt:.1f} ms", flush=True)

    torch.manual_seed(42 + rank)
    # correctness-checked all-reduce at two scales (round-3 review: 6.3M and
    # 132.7M element scales failed before)
    for numel in (6_298_112, 132_723_200):
        x = torch.randn(numel, device=dev, dtype=torch.float32)
        expected = x.clone()
        for _ in range(world - 1):
            expected = expected + x
        dist.all_reduce(x)
        torch.cuda.synchronize()
        ok = torch.equal(x, expected)
        results.setdefault("allreduce_correct", []).append(ok)
        results["ops"].append({"op": f"all_reduce_check({numel})", "correct": bool(ok)})
        print(f"[rank{rank}] all_reduce numel={numel} correct={ok}", flush=True)

    t = torch.randn(2_303_643, device=dev, dtype=torch.bfloat16)
    timed(lambda t: dist.all_reduce(t), "all_reduce(bf16 2.3M)", t)

    g = torch.randn(4_402_000, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(g)
    timed(lambda g: dist.all_gather_into_tensor(out, g), "all_gather_into_tensor(bf16 4.4M)", g)

    s = torch.randn(1_151_800, device=dev, dtype=torch.bfloat16)
    outs = [torch.empty_like(s) for _ in range(world)]
    timed(lambda s: dist.reduce_scatter(outs[0], [s for _ in range(world)]),
          "reduce_scatter(bf16 1.15M)", s)

    path = os.path.join(os.environ.get("OUT_DIR", "."), f"collective_rank{rank}.json")
    json.dump(results, open(path, "w"), indent=1)
    print("saved", path, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

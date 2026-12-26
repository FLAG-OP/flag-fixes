import os, sys, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
dev = torch.device("cuda", 0); torch.cuda.set_device(dev)
op = sys.argv[1]
dist.init_process_group("nccl")
print(f"[{rank}] init done (op={op})", flush=True)
if op == "barrier":
    dist.barrier()
elif op == "allreduce_8":
    x = torch.ones(8, device=dev); dist.all_reduce(x); print(f"[{rank}] val:", x.tolist(), flush=True)
elif op == "allreduce_1M":
    x = torch.ones(1_048_576, device=dev); dist.all_reduce(x); print(f"[{rank}] val:", x[0].item(), flush=True)
elif op == "broadcast":
    t = torch.ones(8, device=dev) * 3; dist.broadcast(t, 0); print(f"[{rank}] val:", t.tolist()[:3], flush=True)
elif op == "all_gather":
    i = torch.ones(64, device=dev, dtype=torch.bfloat16) * (rank + 1)
    o = torch.empty(128, device=dev, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(o, i); print(f"[{rank}] val:", o[::32].tolist(), flush=True)
elif op == "reduce_scatter":
    r = torch.ones(128, device=dev, dtype=torch.bfloat16) * (rank + 1)
    o = torch.empty(64, device=dev, dtype=torch.bfloat16)
    dist.reduce_scatter(o, [r[:64], r[64:]]); print(f"[{rank}] val:", o[::32].tolist(), flush=True)
torch.cuda.synchronize()
print(f"[{rank}] {op} DONE", flush=True)
dist.destroy_process_group()

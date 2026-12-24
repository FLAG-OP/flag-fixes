import os, sys, torch, torch.distributed as dist
# FIX (owner-confirmed): use LOCAL_RANK from torchrun — hardcoding cuda:0 for
# every rank put all ranks on the FIRST visible card, BKCL found no inter-card
# link ("no XPULINK ring found" -> "Fallback to PCIE") and every data-moving
# collective hung. LOCAL_RANK selection makes all ops pass on healthy pairs.
dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
torch.cuda.set_device(dev)
rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
op = sys.argv[1] if len(sys.argv) > 1 else "allreduce_8"
dist.init_process_group("nccl")
print(f"[{rank}] init done (op={op}, device=cuda:{dev.index})", flush=True)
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
    outs = [torch.empty(64, device=dev, dtype=torch.bfloat16) for _ in range(world)]
    dist.all_gather(outs, i)
    o = torch.cat(outs); print(f"[{rank}] val:", o[::32].tolist(), flush=True)
elif op == "reduce_scatter":
    r = torch.ones(128, device=dev, dtype=torch.bfloat16) * (rank + 1)
    o = torch.empty(64, device=dev, dtype=torch.bfloat16)
    dist.reduce_scatter(o, [r[:64], r[64:]]); print(f"[{rank}] val:", o[::32].tolist(), flush=True)
torch.cuda.synchronize()
print(f"[{rank}] {op} DONE", flush=True)
dist.destroy_process_group()

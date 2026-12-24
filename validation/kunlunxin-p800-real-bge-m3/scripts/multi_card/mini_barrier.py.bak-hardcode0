import os, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
print(f"[{rank}] init start", flush=True)
dist.init_process_group("nccl")
print(f"[{rank}] init done", flush=True)
print(f"[{rank}] before barrier", flush=True)
dist.barrier()
print(f"[{rank}] after barrier", flush=True)
t = torch.ones(8, device=dev) * 2
dist.all_reduce(t)
print(f"[{rank}] after all_reduce:", t.tolist(), flush=True)

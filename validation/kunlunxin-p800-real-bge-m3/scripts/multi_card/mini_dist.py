import os, torch, torch.distributed as dist
# LOCAL_RANK per-rank device selection. The pre-fix version (archived as
# mini_dist.py.bak-hardcode0) pinned every rank to cuda:0 — torchrun does not
# split CUDA_VISIBLE_DEVICES, so all ranks crowded one card and the probe
# manufactured the false "2-rank collectives hang" artifact (2026-12-24).
rank = int(os.environ["RANK"])
local = int(os.environ.get("LOCAL_RANK", "0"))
world = int(os.environ.get("WORLD_SIZE", "1"))
dev = torch.device("cuda", local)
torch.cuda.set_device(dev)
print(f"[{rank}] init_process_group start on cuda:{local}", flush=True)
dist.init_process_group("nccl")
print(f"[{rank}] init done", flush=True)
x = torch.ones(8, device=dev) * (rank + 1)
print(f"[{rank}] before tiny all_reduce", flush=True)
dist.all_reduce(x)
print(f"[{rank}] after tiny all_reduce:", x.tolist(), flush=True)
g = torch.randn(4_402_000, device=dev, dtype=torch.bfloat16) * 0.01
out = torch.empty(g.numel() * world, device=dev, dtype=g.dtype)
print(f"[{rank}] before all_gather 4.4M", flush=True)
dist.all_gather_into_tensor(out, g)
print(f"[{rank}] after all_gather 4.4M", flush=True)
dist.destroy_process_group()
print(f"[{rank}] done", flush=True)

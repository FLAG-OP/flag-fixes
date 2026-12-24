import os, torch, torch.distributed as dist
# LOCAL_RANK per-rank device selection (pre-fix version pinned all ranks to
# cuda:0; archived as mini_barrier.py.bak-hardcode0, 2026-12-24).
rank = int(os.environ["RANK"])
local = int(os.environ.get("LOCAL_RANK", "0"))
dev = torch.device("cuda", local)
torch.cuda.set_device(dev)
print(f"[{rank}] init start on cuda:{local}", flush=True)
dist.init_process_group("nccl")
print(f"[{rank}] init done", flush=True)
print(f"[{rank}] before barrier", flush=True)
dist.barrier()
print(f"[{rank}] after barrier", flush=True)
t = torch.ones(8, device=dev) * 2
dist.all_reduce(t)
print(f"[{rank}] after all_reduce:", t.tolist(), flush=True)

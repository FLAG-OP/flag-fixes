"""Hot-shape GELU decomposition (round-7 item 3): per-config host enqueue vs
device execution on the FULL-SIZE hot shapes (branch fc1 outputs, bf16)."""
import argparse
import json
import statistics
import sys
from pathlib import Path

import time
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
import npuprof

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="native", choices=["native", "gems_selective"])
ap.add_argument("--out", required=True)
args = ap.parse_args()

if args.config != "native":
    import flag_gems
    flag_gems.only_enable(include=["gelu", "gelu_backward", "gelu_and_mul"])

SHAPES = [(10, 474, 4096), (10, 298, 4096), (10, 454, 4096)]  # 热态 fc1 输出（negative 分支）
res = {"config": args.config, "shapes": {}}
for M, L, N in SHAPES:
    x = torch.randn(M, L, N, device="npu", dtype=torch.bfloat16, requires_grad=True)
    def fwd_bwd():
        y = F.gelu(x)
        y.backward(torch.ones_like(y))
        torch.npu.synchronize()
    for _ in range(3):
        fwd_bwd()
    ks = npuprof.profile_kernels(fwd_bwd, iters=3, warmup=1)
    gelu_dev = {n: us for n, us in ks["device_dur_us_sum"].items() if "gelu" in n.lower()}
    # round-9: HOST submit time properly separated from device sync
    # (the old "nosync" loop still called fwd_bwd which contains synchronize)
    fwd_no_sync = lambda: F.gelu(x)  # just the forward enqueue, no backward/sync
    for _ in range(3): fwd_no_sync()
    torch.npu.synchronize()  # sync BEFORE timing starts
    t0 = time.perf_counter()
    for _ in range(20): fwd_no_sync()
    t_enqueue = (time.perf_counter() - t0) / 20 * 1e3  # pure enqueue (no sync)
    torch.npu.synchronize()  # sync AFTER reading the clock
    # full fwd+bwd with sync (for reference)
    for _ in range(3): fwd_bwd()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(20): fwd_bwd()
    torch.npu.synchronize()
    t_full = (time.perf_counter() - t0) / 20 * 1e3
    res["shapes"][f"{M}x{L}x{N}"] = {
        "device_us_per_3iters": gelu_dev,
        "enqueue_names": ks["enqueue_names"][:8],
        "enqueue_instances_per_iter": round(ks["enqueue_instances"] / 3, 1),
        "host_enqueue_ms_per_iter": round(t_enqueue, 3),
        "full_fwd_bwd_ms_per_iter_sync": round(t_full, 3),
        "note": "host_enqueue = forward-only submit (no sync inside loop); full = fwd+bwd+sync",
    }
    del x
with open(args.out, "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1)[:900])

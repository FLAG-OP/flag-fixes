"""Ascend 910C probe 3: (a) size-scaling of native vs FlagGems overhead;
(b) selective enable hit/miss evidence via torch_npu profiler at perf shapes
(bf16). All configs run in ISOLATED subprocesses (enable() at import would
contaminate same-process native labels).
"""
import argparse
import json
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/probe3_scaling_hits.json")
args = ap.parse_args()


CODE = r'''
import json, sys
import torch
import torch.nn.functional as F
import npuprof  # provided via PYTHONPATH scripts dir
mode = sys.argv[1]
out = {}
if mode != "native":
    import flag_gems
    if mode == "selective":
        flag_gems.only_enable(include=["gelu", "gelu_backward", "gelu_and_mul"])
    else:
        flag_gems.enable()

import statistics
def p50(fn, iters=15, warmup=3):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    ev=[(torch.npu.Event(True),torch.npu.Event(True)) for _ in range(iters)]
    for s,e in ev:
        s.record(); fn(); e.record()
    torch.npu.synchronize()
    return round(statistics.median(sorted(s.elapsed_time(e) for s,e in ev)),4)

g=torch.Generator(device="cpu").manual_seed(3)
sizes={"1.2M":1228800,"12.25M":12288000,"98M":98304000}
scale={}
for nm,n in sizes.items():
    x=(torch.randn(n,generator=g,dtype=torch.float32)).to("npu")
    xb=x.to(torch.bfloat16)
    scale[nm]={"gelu_fp32":p50(lambda:F.gelu(x)),"add_fp32":p50(lambda:x+x),
               "gelu_bf16":p50(lambda:F.gelu(xb)),
               "cast_fp16":p50(lambda:x.to(torch.float16))}
out["scaling"]=scale
out["mode"]=mode

# profiler hit evidence at perf shape (bf16 gelu)
ks = npuprof.profile_kernels(lambda: F.gelu(xb), iters=2, warmup=1)
out["gelu_bf16_kernels"] = ks["enqueue_names"][:5] or ks["device_kernel_names"][:3]
ks = npuprof.profile_kernels(lambda: torch.max(x.float(),dim=-1), iters=2, warmup=1)
out["findmax_kernels"] = (ks["enqueue_names"] + ks["device_kernel_names"])[:4]
ks = npuprof.profile_kernels(lambda: xb+xb, iters=2, warmup=1)
out["add_bf16_kernels"] = (ks["enqueue_names"] + ks["device_kernel_names"])[:4]
print(json.dumps(out))
'''

res = {}
py = sys.executable
here = os.path.dirname(os.path.abspath(__file__))
for mode in ("native", "full", "selective"):
    env = dict(os.environ)
    # children need: the flag_gems tree (inherited via PYTHONPATH) + scripts dir (npuprof)
    env["PYTHONPATH"] = here + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    p = subprocess.run(
        [py, "-c", CODE, mode],
        env=env,
        capture_output=True, text=True, timeout=1800,
    )
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"probe3 child {mode} failed rc={p.returncode}")
    res[mode] = json.loads(p.stdout.strip().splitlines()[-1])

with open(args.out, "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))

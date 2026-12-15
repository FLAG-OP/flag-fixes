"""Ascend 910C probe 7: platform blocker candidates under FlagGems enable
(sdpa training shapes, matmul backward, fp16/bf16 gelu tails) — same policy
as ZW810E issue #5: each case triggers ONCE in an isolated subprocess with a
hard timeout; hang -> exit non-zero; no retries (issue #4 device-anomaly
rule). Controls are inference-shaped / forward-only variants.
"""
import json
import os
import subprocess
import sys

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
TIMEOUT = 300

CASES = {
    "F1_sdpa_fwd_fp32_training_shape": """
import torch, torch.nn.functional as F, flag_gems
flag_gems.enable()
q = torch.randn(1,8,128,256,device='npu',requires_grad=True)
att = F.scaled_dot_product_attention(q,q,q)
torch.npu.synchronize(); att.sum().backward(); torch.npu.synchronize()
print("DONE")
""",
    "F1_control_sdpa_bf16_inference_shape": """
import torch, torch.nn.functional as F, flag_gems
flag_gems.enable()
q = torch.randn(8,16,512,64,device='npu',dtype=torch.bfloat16)
att = F.scaled_dot_product_attention(q,q,q)
torch.npu.synchronize(); print("DONE", att.shape)
""",
    "F2_matmul_bwd_fp32": """
import torch, flag_gems
flag_gems.enable()
w = torch.randn(256,512,device='npu',requires_grad=True)
x = torch.randn(8,128,256,device='npu')
(x@w).sum().backward(); torch.npu.synchronize()
print("DONE", w.grad.shape)
""",
    "F2_control_matmul_fwd_fp32": """
import torch, flag_gems
flag_gems.enable()
w = torch.randn(256,512,device='npu')
x = torch.randn(8,128,256,device='npu')
y = (x@w); torch.npu.synchronize()
print("DONE", y.shape)
""",
    "F3_gelu_tanh_bf16_bwd": """
import torch, torch.nn.functional as F, flag_gems
flag_gems.enable()
x = torch.randn(2048,1280,device='npu',dtype=torch.bfloat16,requires_grad=True)
y = F.gelu(x, approximate='tanh'); y.sum().backward(); torch.npu.synchronize()
print("DONE")
""",
    "F3_control_gelu_none_fp16_fwd": """
import torch, torch.nn.functional as F, flag_gems
flag_gems.enable()
x = torch.randn(2048,1280,device='npu',dtype=torch.float16)
y = F.gelu(x); torch.npu.synchronize()
print("DONE", y.shape)
""",
    "F5_gelu_transposed_fp32": """
import torch, torch.nn.functional as F, flag_gems
g = torch.Generator(device="cpu").manual_seed(7)
x = (torch.randn(64, 128, generator=g)).to('npu')
y_native = F.gelu(x)
flag_gems.enable()
y_gem_t = F.gelu(x.t().contiguous().t())
torch.npu.synchronize()
diff = float((y_gem_t - y_native).abs().max())
print('TRANSPOSED_GELU_MISMATCH diff=%.6f' % diff)
if diff > 1e-3:
    raise SystemExit(1)
print('DONE')
""",
    "F5_control_gelu_contig_fp32": """
import torch, torch.nn.functional as F, flag_gems
g = torch.Generator(device="cpu").manual_seed(7)
x = (torch.randn(64, 128, generator=g)).to('npu')
y_native = F.gelu(x)
flag_gems.enable()
y_gem = F.gelu(x)
torch.npu.synchronize()
diff = float((y_gem - y_native).abs().max())
print('CONTIG_CONTROL diff=%.6f' % diff)
if diff > 1e-3:
    raise SystemExit(1)
print('DONE')
""",
    "F4_chunk_bwd_fp32": """
import torch, flag_gems
flag_gems.enable()
x = torch.randn(8,16,96,device='npu',requires_grad=True)
q,k,v = x.chunk(3,dim=-1)
q.sum().backward(); torch.npu.synchronize()
print("DONE")
""",
    "F4_control_chunk_native": """
import torch
x = torch.randn(8,16,96,device='npu',requires_grad=True)
q,k,v = x.chunk(3,dim=-1)
q.sum().backward(); torch.npu.synchronize()
print("DONE")
""",
}

res = {}
for name, code in CASES.items():
    env = dict(os.environ)  # inherit CANN/ASCEND env + PYTHONPATH tree under test
    try:
        p = subprocess.run([PY, "-u", "-c", code], env=env, capture_output=True, text=True, timeout=TIMEOUT)
        done = "DONE" in p.stdout
        res[name] = {"completed": done, "rc": p.returncode, "stdout_tail": p.stdout.strip()[-120:], "stderr_tail": p.stderr.strip()[-300:]}
    except subprocess.TimeoutExpired:
        res[name] = {"completed": False, "rc": "TIMEOUT", "note": f"no completion within {TIMEOUT}s; killed; single trigger, no retry"}

res["conclusion"] = {
    "policy": "single isolated trigger per case, no retries (issue #4 device-anomaly rule); any TIMEOUT registers a platform blocker pending isolated re-verification",
    "note": "controls isolate the subject path (training shape / backward / dtype tail)",
}
with open("results/probe7_platform_blockers.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
hangs = [k for k, v in res.items() if isinstance(v, dict) and v.get("rc") == "TIMEOUT"]
fails = [k for k, v in res.items() if isinstance(v, dict) and v.get("rc") not in (0, "TIMEOUT")]
print("HANGS:", hangs)
print("FAILS:", fails)
sys.exit(1 if (hangs or fails) else 0)

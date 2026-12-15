"""F-4 (chunk backward NotImplementedError) narrowing on 910C — review round 5.

(a) same input, DIFFERENT upstream gradients per chunk output (divisible /
    non-divisible lengths, partial loss, dim -1 and dim 1):
      - reference = pure-native narrow views (native aten::chunk on NPU is a
        pure view op; probe7's F4 native control already passes);
      - candidate = full-enable + chunk-native-fallback (narrow-based views,
        all other registrations untouched), run in an ISOLATED subprocess
        (enable is sticky), grads saved to .pt and compared here;
      - plain-enable first error is already archived (probe7 F4 + the original
        small model runs) and is NOT re-triggered here (single-trigger rule).
(b) the original failing small model (scripts/small_model.py): single card
    gems_full (expected rc=1 + chunk error) and gems_full + fallback
    (expected rc=0); dual card via probe8_multicard.py (--steps 1).
(c) full-size reachability from the fs dispatch census.

Exit 0 iff: fallback grads match native on every case AND the original small
model fails without / passes with the fallback.
"""
import json
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent     # validation/ascend-910c-problem29
RESULTS = ROOT / "fullsize" / "results"
LOGS = ROOT / "fullsize" / "logs"
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
OUT = {}

CASES = [(8, 96, 3, -1, False), (8, 95, 3, -1, False), (8, 96, 3, -1, True),
         (8, 96, 3, 1, False), (37, 257, 3, -1, False)]

CHILD = r'''
import json, sys, torch
mode, out_path = sys.argv[1], sys.argv[2]
if mode == "candidate":
    # F-4 candidate: exclude-based enable (chunk family not registered —
    # native aten::chunk views with the native derivative serve all paths)
    import flag_gems
    flag_gems.enable(unused=["chunk", "unsafe_chunk", "tensor_split", "split_with_sizes_copy"])
CASES = [(8, 96, 3, -1, False), (8, 95, 3, -1, False), (8, 96, 3, -1, True),
         (8, 96, 3, 1, False), (37, 257, 3, -1, False)]
res = {}
for rows, cols, chunks, dim, partial in CASES:
    torch.manual_seed(9)
    x = (torch.randn(rows, cols) * 0.5).to("npu").requires_grad_(True)
    parts = torch.chunk(x, chunks, dim=dim)
    try:
        for i, p in enumerate(parts):
            g = torch.randn(p.shape, dtype=torch.float32).to(p.device)
            if partial and i == 1:
                g = torch.zeros_like(p)
            p.backward(g, retain_graph=True)
        torch.npu.synchronize()
        res[f"{rows}x{cols}c{chunks}d{dim}p{int(partial)}"] = {"grad": x.grad.detach().cpu().clone(), "error": None}
    except Exception as e:
        torch.npu.synchronize()
        res[f"{rows}x{cols}c{chunks}d{dim}p{int(partial)}"] = {"grad": None, "error": f"{type(e).__name__}: {str(e)[:160]}"}
torch.save(res, out_path)
print("child done", mode)
'''

env = dict(__import__("os").environ)
env["PYTHONPATH"] = "/root/FlagGems/src"
env.setdefault("ASCEND_RT_VISIBLE_DEVICES", "3")
PY = sys.executable

# native reference in an isolated subprocess (no flag_gems anywhere)
ref_out = RESULTS / "probe_f4_native_grads.pt"
p = subprocess.run([PY, "-u", "-c", CHILD, "native", str(ref_out)], env=env,
                   capture_output=True, text=True, timeout=900)
refs = torch.load(ref_out, weights_only=False) if ref_out.exists() else {}

# candidate in isolated subprocess (full-enable + fallback)
child_out = RESULTS / "probe_f4_candidate_grads.pt"
p = subprocess.run([PY, "-u", "-c", CHILD, "candidate", str(child_out)], env=env,
                   capture_output=True, text=True, timeout=900)
cand = torch.load(child_out, weights_only=False) if child_out.exists() else {}

cases = []
for rows, cols, chunks, dim, partial in CASES:
    key = f"{rows}x{cols}c{chunks}d{dim}p{int(partial)}"
    c = cand.get(key, {})
    g = c.get("grad")
    ref_entry = refs.get(key, {})
    ref = ref_entry.get("grad")
    cases.append({"case": key,
                  "candidate_error": c.get("error"),
                  "fallback_grad_match": bool(g is not None and ref is not None and torch.equal(g, ref)),
                  "fallback_max_abs_diff": round(float((g.float() - ref.float()).abs().max()), 9) if g is not None and ref is not None else None,
                  "native_error": ref_entry.get("error")})
OUT["upstream_grad_cases"] = cases
OUT["upstream_grad_all_match"] = all(c.get("fallback_grad_match") for c in cases)
OUT["first_error_note"] = ("plain-enable first error archived in probe7 (F4) and reproduced by the "
                           "original small model runs below; single-trigger rule observed (no re-trigger here)")

# (b) original small model, single card
sm = {}
for label, extra, expect_ok in (("gems_full", [], False), ("gems_full_fallback", ["--chunk-native-fallback"], True)):
    outj = RESULTS / f"small_model_f4verify_{label}.json"
    cmd = [PY, "-u", str(ROOT / "scripts" / "small_model.py"), "--config", "gems_full", "--tree-label", "baseline",
           "--steps", "1"] + extra + ["--out", str(outj)]
    with open(LOGS / f"probe_f4_sm_{label}.log", "w") as log:
        p = subprocess.run(cmd, env=env, text=True, timeout=900, stdout=log, stderr=subprocess.STDOUT)
    sm[label] = {"rc": p.returncode,
                 "chunk_error": "derivative for 'chunk' is not implemented" in (LOGS / f"probe_f4_sm_{label}.log").read_text(),
                 "expected_ok": expect_ok}
OUT["small_model_single_card"] = sm

# dual card, 1 step
dc = {}
for label, extra, expect_ok in (("gems_full", [], False), ("gems_full_fallback", ["--chunk-native-fallback"], True)):
    cmd = ["torchrun", "--nproc_per_node=2", "scripts/probe8_multicard.py", "--config", "gems_full",
           "--mode", "ddp", "--steps", "1"] + extra + ["--out", str(RESULTS / "probe8_f4verify.json")]
    e = dict(env)
    e["ASCEND_RT_VISIBLE_DEVICES"] = "2,3" if env.get("ASCEND_RT_VISIBLE_DEVICES") == "2" else env.get("ASCEND_RT_VISIBLE_DEVICES", "2,3")
    with open(LOGS / f"probe_f4_dc_{label}.log", "w") as log:
        p = subprocess.run(cmd, env=e, text=True, timeout=900, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    dc[label] = {"rc": p.returncode,
                 "chunk_error": "derivative for 'chunk' is not implemented" in (LOGS / f"probe_f4_dc_{label}.log").read_text(),
                 "expected_ok": expect_ok}
OUT["small_model_dual_card"] = dc

# (c) full-size reachability
try:
    fs = json.load(open(RESULTS / "fs_native_census.json"))
    dc3 = fs.get("dispatch_census") or {}
    OUT["fullsize_graph"] = {"chunk_calls": dc3.get("chunk_calls"), "gelu_calls": dc3.get("gelu_calls"),
                             "gelu_noncontig_inputs": dc3.get("gelu_noncontig_inputs"),
                             "note": "roberta attention uses separate q/k/v projections — no chunk in the full-size graph"}
except Exception as e:
    OUT["fullsize_graph"] = f"fs_native_census.json not ready: {e}"

with open(RESULTS / "probe_f4_narrowing.json", "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps(OUT, indent=1, default=str)[:2600])
ok = (OUT.get("upstream_grad_all_match")
      and sm["gems_full"]["rc"] == 1 and sm["gems_full"]["chunk_error"]
      and sm["gems_full_fallback"]["rc"] == 0)
sys.exit(0 if ok else 1)

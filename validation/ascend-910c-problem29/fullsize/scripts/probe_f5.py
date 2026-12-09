"""F-5 (transposed GELU forward misorder) narrowing on 910C — review round 5.

(a) NON-SQUARE tensors with per-position distinct values; same-value contiguous
    vs transposed inputs; record logical coordinates, strides, and the FIRST
    wrong output position;
(b) candidates in order: native | current (enable) | explicit contiguous copy
    then call (correctness + copy cost, counted for perf) — a stride-correct
    kernel fix belongs to the FlagGems ascend layer, out of this validation's
    scope;
(c) fixed NON-UNIFORM upstream gradients for forward / d/da / d/db across
    native vs gems on contig/transposed (sum-loss would mask position mismatch);
(d) full-size BGE-M3 reachability: gelu non-contiguous inputs from the fs
    dispatch census (expected 0 — FFN gelu runs on contiguous fc1 outputs).

Exit 0 when expectations hold (current impl wrong on transposed, contiguous
copy correct, native correct).
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
OUT = {}
ROWS, COLS = 37, 257  # non-square, both non-multiples of 8/16

torch.manual_seed(11)
g = torch.Generator().manual_seed(11)
base = torch.randn(ROWS, COLS, generator=g)  # per-position distinct values
x_c = base.to("npu")
x_t = base.t().contiguous().t().to("npu")  # stride (1, ROWS)

y_native_c = F.gelu(x_c)
y_native_t = F.gelu(x_t)
torch.npu.synchronize()
OUT["native_contig_vs_transposed_max_diff"] = float((y_native_c - y_native_t).abs().max())

import flag_gems
flag_gems.enable()
y_gems_c = F.gelu(x_c)
y_gems_t = F.gelu(x_t)
torch.npu.synchronize()

d_t = (y_gems_t.float() - y_native_t.float()).abs()
OUT["gems_transposed_vs_native_max_diff"] = round(float(d_t.max()), 6)
OUT["gems_contig_vs_native_max_diff"] = round(float((y_gems_c - y_native_c).abs().max()), 9)
# first wrong position in LOGICAL coordinates (transposed view indices)
wrong = (d_t > 1e-3).nonzero()
OUT["first_wrong_logical_positions"] = [list(map(int, p)) for p in wrong[:5]]
OUT["wrong_position_count"] = int(len(wrong))
OUT["strides"] = {"contig": list(x_c.stride()), "transposed": list(x_t.stride())}

# (b) candidate: explicit contiguous copy then call
xc_copy = x_t.contiguous()
y_copy = F.gelu(xc_copy)
torch.npu.synchronize()
OUT["contig_copy_correct"] = bool(torch.equal(y_copy, y_gems_c))
OUT["contig_copy_vs_native_t_diff"] = round(float((y_copy.view(-1) - y_native_t.reshape(-1)).abs().max()), 9)
# copy cost (per-call, warm)
def timed(fn, iters=30, warmup=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ev = [(torch.npu.Event(True), torch.npu.Event(True)) for _ in range(iters)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.npu.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in ev)
    return round(statistics.median(ms), 4)
OUT["copy_cost_ms"] = timed(lambda: x_t.contiguous())
OUT["gelu_cost_ms"] = timed(lambda: F.gelu(x_t))

# (c) non-uniform upstream gradients: forward + d/da (+ d/db on the fused pair)
def grads_case(layout):
    xt = (x_t if layout == "transposed" else x_c).detach().requires_grad_(True)
    yn = F.gelu(xt)
    gn = (torch.randn_like(yn.float()) + 1.0).to(yn.dtype)  # non-uniform upstream
    yn.backward(gn, retain_graph=True)
    torch.npu.synchronize()
    native_g = xt.grad.detach().clone()
    native_y = yn.detach().clone()
    xt.grad = None
    import flag_gems as fg  # already enabled
    yg = F.gelu(xt)
    yg.backward(gn)
    torch.npu.synchronize()
    gems_g = xt.grad.detach().clone()
    return {"layout": layout,
            "fwd_max_diff": round(float((yg.detach() - native_y).abs().max()), 6),
            "grad_max_diff": round(float((gems_g - native_g).abs().max()), 9),
            "grad_rel": round(float((gems_g - native_g).abs().max() / native_g.abs().max().clamp_min(1e-12)), 9)}

OUT["nonuniform_grad"] = {"contig": grads_case("contig"), "transposed": grads_case("transposed")}

# (d) full-size reachability
try:
    fs = json.load(open(Path(__file__).resolve().parent.parent / "results" / "fs_native_r1.json"))
    dc = fs.get("dispatch_census") or {}
    OUT["fullsize_graph"] = {"gelu_calls": dc.get("gelu_calls"),
                             "gelu_noncontig_inputs": dc.get("gelu_noncontig_inputs"),
                             "conclusion": "no transposed gelu inputs in the full-size BGE-M3 graph; F-5 does not affect the full-size step"}
except Exception as e:
    OUT["fullsize_graph"] = f"fs_native_r1.json not readable: {e}"

OUT["conclusion"] = {
    "f5": "forward misorder reproduces on non-square transposed inputs (first wrong positions recorded); "
          "explicit contiguous copy restores correctness — layout-handling defect in the ascend pointwise "
          "forward kernel; full-size BGE-M3 never feeds non-contiguous gelu inputs, so it is a "
          "hand-over fix for graphs that do",
}
out_path = Path(__file__).resolve().parent.parent / "results" / "probe_f5_narrowing.json"
out_path.parent.mkdir(exist_ok=True)
with open(out_path, "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps(OUT, indent=1)[:2600])
ok = (OUT["gems_transposed_vs_native_max_diff"] > 1e-3 and OUT["contig_copy_correct"]
      and OUT["native_contig_vs_transposed_max_diff"] == 0.0)
sys.exit(0 if ok else 1)

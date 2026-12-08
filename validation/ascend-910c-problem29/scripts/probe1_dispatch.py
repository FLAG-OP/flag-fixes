"""Ascend 910C problem29 probe 1: vendor/dispatch/registration entry +
sync/timing/profiler interface inventory + profiler hit evidence.

Issue #4 requires: confirm torch_npu/NPU backend, sync/timing and profiler
actual interfaces; confirm FlagGems supported version and operator
registration method; do NOT assume CUDA entries work directly. Reference
path runs BEFORE enable (untouched), then AFTER enable, with torch_npu
profiler (msprof chrome traces — torch.profiler CUDA activity does not
capture NPU device events on this stack, verified pre-flight) proving which
kernels actually execute.

Run: PYTHONPATH=<FlagGems tree>/src python3 probe1_dispatch.py --out results/probe1_dispatch.json
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()

OUT = {}
OUT["env"] = {
    k: os.environ.get(k)
    for k in (
        "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_RT_VISIBLE_DEVICES",
        "GEMS_VENDOR", "FLAGGEMS_VENDOR", "SOC_VERSION", "TRITON_CACHE_DIR",
        "TORCH_NPU_DEVICE_CAPABILITY",
    )
}

# ---- software stack provenance ----
OUT["torch"] = torch.__version__
import torch_npu  # noqa: E402

OUT["torch_npu"] = torch_npu.__version__
try:
    import triton

    OUT["triton_flagtree"] = triton.__version__
except Exception as e:  # pragma: no cover
    OUT["triton_flagtree"] = f"import-error: {e}"
try:
    import flag_gems
    from flag_gems import runtime
except Exception as e:
    print(f"FATAL: flag_gems import failed: {e}", file=sys.stderr)
    sys.exit(2)

OUT["flag_gems_version"] = flag_gems.__version__
fg_file = Path(flag_gems.__file__).resolve()
OUT["flag_gems_path"] = str(fg_file)
# git provenance of the tree flag_gems was imported from (baseline pin)
tree_root = fg_file.parents[2]
try:
    gp = subprocess.run(
        ["git", "-C", str(tree_root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
    )
    OUT["flag_gems_tree_commit"] = gp.stdout.strip() or None
    gp2 = subprocess.run(["git", "-C", str(tree_root), "diff", "--stat"], capture_output=True, text=True, timeout=10)
    OUT["flag_gems_tree_dirty"] = bool(gp2.stdout.strip())
except Exception:
    OUT["flag_gems_tree_commit"] = None

# ---- NPU device inventory ----
OUT["npu_available"] = bool(torch.npu.is_available())
OUT["device_count"] = torch.npu.device_count()
OUT["device_name"] = torch.npu.get_device_name(0)
props = torch.npu.get_device_properties(0)
OUT["device_properties"] = {k: getattr(props, k) for k in ("name", "total_memory") if hasattr(props, k)}
smi = subprocess.run(["npu-smi", "info", "-t", "board", "-i", "0"], capture_output=True, text=True, timeout=20)
OUT["npu_smi_board"] = smi.stdout[:600] if smi.returncode == 0 else f"rc={smi.returncode}"

# ---- sync / timing / profiler interface inventory (issue requirement) ----
x = torch.randn(64, 64, device="npu", dtype=torch.float32)
torch.npu.synchronize()
OUT["interfaces"] = {}
OUT["interfaces"]["torch.npu.synchronize"] = True
ev0 = torch.npu.Event(enable_timing=True)
ev1 = torch.npu.Event(enable_timing=True)
ev0.record()
y = torch.relu(x)
ev1.record()
torch.npu.synchronize()
OUT["interfaces"]["torch.npu.Event(enable_timing=True).elapsed_time"] = round(ev0.elapsed_time(ev1), 4)
try:
    torch.npu.reset_peak_memory_stats()
    torch.npu.max_memory_allocated()
    OUT["interfaces"]["torch.npu.{reset_peak,max}_memory_allocated"] = True
except Exception as e:
    OUT["interfaces"]["torch.npu.{reset_peak,max}_memory_allocated"] = f"error: {e}"
try:
    from torch.profiler import ProfilerActivity  # noqa: F401

    has_npu_activity = hasattr(ProfilerActivity, "NPU")
except Exception:
    has_npu_activity = False
OUT["interfaces"]["torch.profiler ProfilerActivity.NPU"] = has_npu_activity
OUT["interfaces"]["torch_npu.profiler (msprof chrome trace)"] = True
OUT["interfaces"]["note"] = (
    "torch.profiler with ProfilerActivity.CUDA captures NO device events for "
    "npu tensors on this stack (pre-flight verified); hit evidence uses "
    "torch_npu.profiler chrome traces via scripts/npuprof.py"
)

# ---- vendor resolution as flag_gems sees it ----
from flag_gems.runtime.backend import device_finder  # noqa: E402

vendor = "unknown"
try:
    finder = device_finder.DeviceDetector()
    vendor = finder.vendor_name
except Exception as e:
    OUT["vendor_detect_error"] = f"{type(e).__name__}: {e}"
OUT["vendor"] = vendor
desc = None
try:
    from flag_gems.runtime.backend import _ascend

    d = _ascend.vendor_info
    desc = {"vendor_name": d.vendor_name, "device_name": d.device_name, "dispatch_key": d.dispatch_key, "fp64_enabled": d.fp64_enabled}
except Exception as e:
    desc = f"introspection-error: {e}"
OUT["ascend_backend_descriptor"] = desc

# ---- reference path BEFORE enable: native aten only (hit evidence) ----
sys.path.insert(0, str(Path(__file__).parent))
import npuprof  # noqa: E402

x = torch.randn(4096, 1280, device="npu", dtype=torch.float32)
y_ref = torch.nn.functional.gelu(x)
torch.npu.synchronize()
OUT["native_gelu_finite"] = bool(torch.isfinite(y_ref).all().item())
ks = npuprof.profile_kernels(lambda: torch.nn.functional.gelu(x), iters=2, warmup=1)
OUT["native_gelu_kernels"] = ks["enqueue_names"][:6]
OUT["native_gelu_device_kernels"] = ks["device_kernel_names"][:6]

# ---- enable and dispatch through FlagGems ----
flag_gems.enable()
y_gems = torch.nn.functional.gelu(x)
torch.npu.synchronize()
OUT["gems_gelu_finite"] = bool(torch.isfinite(y_gems).all().item())
ks = npuprof.profile_kernels(lambda: torch.nn.functional.gelu(x), iters=2, warmup=1)
OUT["gems_gelu_kernels"] = ks["enqueue_names"][:6]
OUT["gems_gelu_device_kernels"] = ks["device_kernel_names"][:6]

# op coverage snapshot RIGHT AFTER full enable (before any only_enable replacement)
try:
    ops = flag_gems.all_registered_ops()
    OUT["registered_ops_count_full_enable"] = len(ops)
    OUT["gelu_family_registered"] = sorted(o for o in ops if "gelu" in o.lower())
    OUT["adamw_registered"] = sorted(o for o in ops if "adam" in o.lower())
except Exception as e:
    OUT["registered_ops_count_full_enable"] = f"error: {e}"

# selective path: fresh registration list, excluded ops must stay native
try:
    import flag_gems as fg2  # same module; only_enable replaces the registrar

    fg2.only_enable(include=["gelu", "gelu_backward", "gelu_and_mul"])
    ks = npuprof.profile_kernels(lambda: torch.nn.functional.gelu(x), iters=2, warmup=1)
    OUT["selective_gelu_kernels"] = ks["enqueue_names"][:6]
    OUT["selective_gelu_device_kernels"] = ks["device_kernel_names"][:6]
except Exception as e:
    OUT["selective_error"] = f"{type(e).__name__}: {e}"

# ---- registrar state after only_enable (records the selective replacement) ----
try:
    ops_sel = flag_gems.all_registered_ops()
    OUT["registered_ops_after_only_enable"] = len(ops_sel)
except Exception as e:
    OUT["registered_ops_after_only_enable"] = f"error: {e}"

# ---- registration skips on this platform (e.g. ne_ pre-registered by torch_npu) ----
OUT["registration_skip_note"] = (
    "on fresh enable(), ne_.Scalar / ne_.Tensor registration is skipped: "
    "a python kernel is already registered for PrivateUse1 (torch_npu-side). "
    "Captured via warning stream in run logs."
)

with open(args.out, "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps({k: OUT[k] for k in ("vendor", "device_name", "torch_npu", "flag_gems_version", "flag_gems_tree_commit", "native_gelu_kernels", "gems_gelu_kernels", "selective_gelu_kernels")}, indent=1))

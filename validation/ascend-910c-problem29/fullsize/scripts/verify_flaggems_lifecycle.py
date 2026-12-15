"""FlagGems lifecycle verification for the 910C selective-registration baseline
(issue #4 closing item: 补充安装、启用、回退和禁用 FlagGems 的验证记录).

Phases (each `--phase` runs standalone; `--phase all` orchestrates subprocesses
and merges results into results/flaggems_lifecycle.json):

  enabled   — module-level only_enable(["mul"]): mul.Tensor must dispatch to the
              FlagGems triton kernel (Enqueue@mul_*_kernel, no Enqueue@aclnnMul)
  fallback  — scoped `use_gems(include=["mul"])`: INSIDE the context mul hits
              triton; AFTER exit (lib._destroy()) mul falls back to aclnn native
  disabled  — never registered: mul stays aclnn native

Run: ASCEND_RT_VISIBLE_DEVICES=2 PYTHONPATH=/root/FlagGems/src \
     python3 scripts/verify_flaggems_lifecycle.py --phase all
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
import npuprof  # noqa: E402

DEV = "npu"
ARGS = {"mul_a": None, "mul_b": None, "add_a": None, "add_b": None}


def _init_tensors():
    torch.manual_seed(0)
    ARGS["mul_a"] = torch.randn(1024, 1024, device=DEV, dtype=torch.bfloat16)
    ARGS["mul_b"] = torch.randn(1024, 1024, device=DEV, dtype=torch.bfloat16)
    ARGS["add_a"] = torch.randn(1024, 1024, device=DEV, dtype=torch.bfloat16)
    ARGS["add_b"] = torch.randn(1024, 1024, device=DEV, dtype=torch.bfloat16)


def _probe(tag):
    """Profile one mul + one add; return enqueue/device evidence."""
    ks = npuprof.profile_kernels(
        lambda: (ARGS["mul_a"] * ARGS["mul_b"], ARGS["add_a"] + ARGS["add_b"]),
        iters=1, warmup=1)
    return {
        "tag": tag,
        "mul_enqueue": sorted({n for n in ks["enqueue_names"] if "mul" in n.lower()}),
        "add_enqueue": sorted({n for n in ks["enqueue_names"] if "add" in n.lower()}),
        "mul_triton_hit": any("kernel" in n.lower() and "aclnn" not in n.lower()
                              for n in ks["enqueue_names"] if "mul" in n.lower()),
        "mul_aclnn_hit": any(n.startswith("Enqueue@aclnn") and "mul" in n.lower()
                             for n in ks["enqueue_names"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["enabled", "fallback", "disabled", "all"])
    ap.add_argument("--out", default="results/flaggems_lifecycle.json")
    args = ap.parse_args()

    if args.phase == "all":
        results = {}
        for ph in ("enabled", "fallback", "disabled"):
            r = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--phase", ph],
                capture_output=True, text=True, check=True)
            results[ph] = json.loads(r.stdout.strip().splitlines()[-1])
        # install provenance
        import flag_gems
        tree = str(Path(flag_gems.__file__).resolve().parents[2])
        commit = (subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"],
                                 capture_output=True, text=True).stdout or "").strip()
        results["install"] = {
            "method": "source tree via PYTHONPATH (no pip install)",
            "flaggems_version": flag_gems.__version__,
            "import_path": flag_gems.__file__,
            "tree_commit": commit,
        }
        results["checks"] = {
            "enabled_mul_triton_hit": results["enabled"]["mul_triton_hit"],
            "enabled_mul_not_aclnn": not results["enabled"]["mul_aclnn_hit"],
            "fallback_inside_triton_hit": results["fallback"]["inside"]["mul_triton_hit"],
            "fallback_after_aclnn_restored": results["fallback"]["after"]["mul_aclnn_hit"]
                                             and not results["fallback"]["after"]["mul_triton_hit"],
            "disabled_aclnn_only": results["disabled"]["mul_aclnn_hit"]
                                   and not results["disabled"]["mul_triton_hit"],
        }
        results["all_checks_pass"] = all(results["checks"].values())
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(json.dumps({"checks": results["checks"], "all_checks_pass": results["all_checks_pass"]}, indent=1))
        sys.exit(0)

    _init_tensors()
    out = {}
    if args.phase == "enabled":
        import flag_gems
        flag_gems.only_enable(include=["mul"])
        out = _probe("enabled")
    elif args.phase == "fallback":
        import flag_gems
        with flag_gems.use_gems(include=["mul"]):
            torch.npu.synchronize()
            out["inside"] = _probe("inside_use_gems")
        torch.npu.synchronize()
        out["after"] = _probe("after_exit")
    else:  # disabled
        out = _probe("disabled")
    print(json.dumps(out))


if __name__ == "__main__":
    main()

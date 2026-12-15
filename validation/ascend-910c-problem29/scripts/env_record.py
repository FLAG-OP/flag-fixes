"""Environment record for ascend-910c-problem29 (issue #4 requirement:
device model/count, driver, firmware, torch, vendor extensions, compiler,
FlagGems commit, env vars, target tree hashes)."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--baseline-tree", default="/root/FlagGems")
ap.add_argument("--candidate-tree", default="/root/FlagGems-candidate")
args = ap.parse_args()


def sh(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return {"rc": p.returncode, "stdout": p.stdout.strip()[:4000], "stderr": p.stderr.strip()[:1000]}
    except Exception as e:
        return {"rc": None, "error": f"{type(e).__name__}: {e}"}


OUT = {"generated_by": Path(__file__).name, "argv": sys.argv[1:]}

# device
OUT["npu_smi_info"] = sh("npu-smi info")
OUT["npu_smi_board0"] = sh("npu-smi info -t board -i 0")
OUT["npu_smi_common_npu0"] = sh("npu-smi info -t common -i 0 -c 0")
OUT["npu_count"] = sh("ls /dev/davinci* 2>/dev/null | grep -v manager | wc -l")["stdout"]

# software stack — in-process imports (subprocess shells lack the ASCEND env)
def _v(mod):
    try:
        return str(getattr(__import__(mod), "__version__", None))
    except Exception as e:
        return f"import-error: {type(e).__name__}: {e}"

OUT["versions"] = {
    "torch": _v("torch"),
    "torch_npu": _v("torch_npu"),
    "flagtree_triton": _v("triton"),
    "python": sys.version,
    "kernel_os": sh("uname -a")["stdout"],
}
for pkg in ("flag_gems", "npu_ops_transformer"):
    OUT["versions"][pkg] = sh(f"python3 -c 'import importlib.metadata as m; print(m.version(\"{pkg}\"))'")["stdout"]

# CANN / driver / firmware
OUT["cann"] = {
    "toolkit_info": sh("cat /usr/local/Ascend/ascend-toolkit/latest/latest/ascend_toolkit_install.info 2>/dev/null || cat /usr/local/Ascend/ascend-toolkit/latest/*/ascend_toolkit_install.info 2>/dev/null"),
    "driver_dir": sh("ls /usr/local/Ascend/driver 2>/dev/null"),
    "version_files": sh("find /usr/local/Ascend -maxdepth 4 -name 'version.info' | head -3 && cat $(find /usr/local/Ascend -maxdepth 4 -name 'version.info' | head -1) 2>/dev/null"),
}

# env vars relevant to the platform run
OUT["env_vars"] = {k: os.environ.get(k) for k in sorted(os.environ) if re.search(r"ASCEND|NPU|CANN|GEMS|FLAG|TRITON|LD_LIBRARY_PATH|PYTHONPATH", k)}

# target trees: commits + dirty state + patch hash
def tree_record(root):
    rec = {"root": root}
    rec["head"] = sh(f"git -C {root} rev-parse HEAD")["stdout"] or None
    rec["describe"] = sh(f"git -C {root} describe --tags 2>/dev/null")["stdout"] or None
    d = sh(f"git -C {root} status --porcelain")["stdout"]
    rec["dirty"] = bool(d.strip())
    rec["dirty_files"] = d.strip()[:2000]
    if rec["dirty"]:
        diff = subprocess.run(f"git -C {root} diff", shell=True, capture_output=True, text=True).stdout
        rec["diff_sha256"] = hashlib.sha256(diff.encode()).hexdigest()[:16]
    return rec

OUT["baseline_tree"] = tree_record(args.baseline_tree)
OUT["candidate_tree"] = tree_record(args.candidate_tree) if os.path.isdir(args.candidate_tree) else None

# what the candidate diff touches (the "platform candidate optimization" group)
if OUT["candidate_tree"] and OUT["candidate_tree"].get("dirty"):
    OUT["candidate_diff_stat"] = sh(f"git -C {args.candidate_tree} diff --stat")["stdout"]

with open(args.out, "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps({"cann": OUT["cann"]["toolkit_info"]["stdout"][:120], "versions": OUT["versions"],
                  "baseline_tree": {"head": OUT["baseline_tree"]["head"], "dirty": OUT["baseline_tree"]["dirty"]},
                  "candidate_tree": {"head": (OUT["candidate_tree"] or {}).get("head"), "dirty": (OUT["candidate_tree"] or {}).get("dirty")}}, indent=1))

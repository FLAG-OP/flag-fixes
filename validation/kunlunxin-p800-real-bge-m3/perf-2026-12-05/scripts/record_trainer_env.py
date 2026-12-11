#!/usr/bin/env python3
"""Record the source/config/env identity of one original-entry trainer run."""
import argparse
import hashlib
import json
import os
import subprocess
import sys


def sha(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fs", required=True)
    ap.add_argument("--fg", default="")
    ap.add_argument("--command", required=True)
    ap.add_argument("--card", required=True)
    ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    files = [
        "flagscale/train/train_retrieval.py",
        "flagscale/train/utils/flaggems.py",
        "flagscale/train/losses/retrieval.py",
        "flagscale/train/datasets/retrieval.py",
        "flagscale/models/retrieval/bge_m3.py",
        "flagscale/models/retrieval/transformer_encoder.py",
    ]
    rec = {
        "config": a.config,
        "config_sha256": sha(a.config),
        "flagscale_tree": a.fs,
        "flaggems_tree": a.fg or None,
        "source_sha256": {f: sha(os.path.join(a.fs, f)) for f in files},
        "fixed_gelu_sha256": sha(os.path.join(a.fg, "flag_gems/runtime/backend/_kunlunxin/ops/gelu.py")) if a.fg else None,
        "command": a.command,
        "card": a.card,
        "env": {k: os.environ.get(k) for k in (
            "PYTHONPATH", "GEMS_VENDOR", "FLAGSCALE_ADAMW_FUSED",
            "XMLIR_MATMUL_FAST_MODE", "XMLIR_MATMUL_FAST_TUNE",
            "XMLIR_ENABLE_LINEAR_FC_FUSION", "USE_FLAGGEMS_CFG",
            "FLAGGEMS_INCLUDE", "MAX_SAMPLES", "EVAL_MAX_SAMPLES",
            "TRITON_CACHE_DIR", "FLAGGEMS_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
        )},
        "extra": json.loads(a.extra),
    }
    code = (
        "import flag_gems, os, hashlib, json;"
        "p=os.path.realpath(flag_gems.__file__);"
        "g=os.path.join(os.path.dirname(p),'runtime/backend/_kunlunxin/ops/gelu.py');"
        "h=hashlib.sha256(open(g,'rb').read()).hexdigest() if os.path.exists(g) else None;"
        "print(json.dumps({'module':p,'gelu_sha256':h}))"
    )
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
        rec["flaggems_actual"] = json.loads(lines[-1]) if lines else {"error": out.stderr[-500:]}
    except Exception as exc:  # noqa: BLE001 - identity metadata must not kill the run
        rec["flaggems_actual"] = {"error": f"{type(exc).__name__}: {exc}"}
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

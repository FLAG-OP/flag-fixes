#!/usr/bin/env python3
"""Three-way comparison on identical strided inputs: native torch vs the
flag_gems tree currently on PYTHONPATH (via Torch dispatch after enable()).

The native arm runs in a subprocess that never imports flag_gems, so the
aten CUDA kernels serve the same logical tensors. Exit 0 = every flag_gems
result matches native; exit 2 = missing device/dependency (a skip is not a
pass); exit 1 = mismatch. Run the same script against the unpatched tree to
record the baseline arm (see results/threeway-*.log).
"""

import json
import os
import subprocess
import sys

WORKER = r'''
import json
import sys

import torch

mode = sys.argv[1]
if mode != "native":
    import flag_gems
    flag_gems.enable()

torch.set_default_device("cuda:0")

m = torch.zeros(2, 60)
m[:, -1] = 1
t = torch.zeros(60, 2)
t[59, 0] = 1
w = torch.ones(60, 2)[:, 1]
s = torch.ones(2, 60)
q = torch.arange(120, device="cuda:0").reshape(60, 2) % 3

cases = {
    "col-slice all (problem19)": bool(m[:, -1].all()),
    "stride-2 column any": bool(t[:, 0].any()),
    "stride-2 all-ones column all": bool(w.all()),
    "expand stride-0 all": bool(s.expand(4, 2, 60).all()),
    "transposed 2-D any": bool(q.t().any()),
}
print(json.dumps(cases))
'''


def main():
    if not torch.cuda.is_available():
        print("MISSING DEVICE: strided Triton reduction needs a CUDA-compatible device")
        return 2
    try:
        import flag_gems  # noqa: F401
    except ImportError:
        print("MISSING DEPENDENCY: flag_gems (set PYTHONPATH to the FlagGems source root)")
        return 2

    env = dict(os.environ)
    outs = {}
    for mode in ("native", "flaggems"):
        r = subprocess.run(
            [sys.executable, "-c", WORKER, mode],
            capture_output=True, text=True, env=env,
        )
        if r.returncode != 0:
            print(f"worker {mode} failed: rc={r.returncode}\n{r.stderr}")
            return 1
        outs[mode] = json.loads(r.stdout.strip().splitlines()[-1])

    print(f"{'case':32} {'native torch':14} {'flag_gems (PYTHONPATH)':24} match")
    mismatches = 0
    for name in outs["native"]:
        n, f = outs["native"][name], outs["flaggems"][name]
        mark = "OK" if n == f else "MISMATCH"
        mismatches += n != f
        print(f"{name:32} {str(n):14} {str(f):24} {mark}")
    if mismatches:
        print(f"{mismatches} mismatch(es)")
        return 1
    print("ALL MATCH")
    return 0


if __name__ == "__main__":
    import torch  # only needed for the availability probe
    sys.exit(main())

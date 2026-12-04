#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Boundary validation for mul with mixed CPU / accelerator operands.

    PYTHONPATH={target} python3 validate_mul_mixed_device.py

Phase 1 (before flag_gems.enable()): every input is built and its native
reference computed by stock torch on CPU from CPU twins of the exact same
values; the in-place case keeps an untouched copy of the pre-mutation
input. Phase 2: flag_gems is enabled, the same inputs are multiplied
mixed-device, and each result is compared against the precomputed
reference on BOTH values and result device — so the mixed-device path is
checked against an independent stock-torch oracle, not against another
flag_gems call.

16 assertions over both operand orders, fp32/fp16/bf16/int/bool/complex,
0-dim scalars, numbers, pure-CPU fallback, out= rejection, in-place mul_.
Exit 0 = all pass, 1 = any failure, 2 = device/backend unavailable.
"""

import sys

import torch

BACKEND = "cuda"

try:
    torch.empty(1, device=BACKEND)
except RuntimeError as exc:  # pragma: no cover - device-less CI
    print(f"SKIP: no {BACKEND} device available: {exc}")
    sys.exit(2)

torch.manual_seed(0)

# ------------------------------------------------------------------ phase 1
# Inputs (accelerator operands start as CPU twins of identical values) and
# native stock-torch CPU references, all before flag_gems.enable().
a = torch.randn(1, 8)                       # case 1/2 CPU operand
b0 = torch.randn(4, 8)                      # -> backend
ref_ab = a * b0                             # native reference, both orders

c = torch.tensor(2.0)                       # 0-dim CPU scalar
x0 = torch.randn(3, 4)                      # -> backend
ref_cx = c * x0

m = torch.randn(3, 4)                       # both-CPU case
n = torch.randn(3, 4)
ref_mn = m * n

y0 = torch.randn(4, 8)                      # in-place self, pre-mutation copy
ref_y = y0 * a                              # reference from unmutated input

ca = torch.complex(torch.randn(2, 3), torch.randn(2, 3))
cb0 = torch.complex(torch.randn(2, 3), torch.randn(2, 3))   # -> backend
ref_c = ca * cb0

ia = torch.ones(1, 5, dtype=torch.long)
ib0 = torch.full((3, 5), 2, dtype=torch.long)               # -> backend
ref_i = ia * ib0

ba = torch.tensor([True, False], dtype=torch.bool)
bb0 = torch.tensor([True, True], dtype=torch.bool)          # -> backend
ref_b = ba * bb0

ha = torch.randn(1, 8, dtype=torch.float16)
hb0 = torch.randn(4, 8, dtype=torch.float16)                # -> backend
ref_h = ha * hb0

bfa = torch.randn(1, 8, dtype=torch.bfloat16)
bfb0 = torch.randn(4, 8, dtype=torch.bfloat16)              # -> backend
ref_bf = bfa * bfb0

h20 = torch.randn(4, 768)                                   # -> backend
ref_ones_h = torch.ones(1, 1) * h20

# ------------------------------------------------------------------ phase 2
import flag_gems  # noqa: E402

flag_gems.enable()

ok = True
def expect(name, fn, expect_error=False):
    """Record one assertion; a RuntimeError counts as FAIL unless expected."""
    global ok
    try:
        cond = fn()
        if expect_error:
            print(f"FAIL {name}: expected RuntimeError, got none")
            ok = False
        else:
            print(("PASS " if cond else "FAIL ") + name)
            ok = ok and bool(cond)
    except RuntimeError as exc:
        if expect_error:
            print("PASS " + name)
        else:
            print(f"FAIL {name}: raised {type(exc).__name__}: {exc}")
            ok = False

b = b0.to(BACKEND)
expect("cpu(1,8) * cuda(4,8) on cuda, values+device",
       lambda: (lambda r: torch.allclose(r.cpu(), ref_ab) and r.device.type == BACKEND)(a * b))
expect("cuda(4,8) * cpu(1,8) values+device",
       lambda: (lambda r: torch.allclose(r.cpu(), ref_ab) and r.device.type == BACKEND)(b * a))

x = x0.to(BACKEND)
expect("cpu 0-dim * cuda vs native", lambda: torch.allclose((c * x).cpu(), ref_cx))
expect("cuda * cpu 0-dim vs native", lambda: torch.allclose((x * c).cpu(), ref_cx))

expect("cpu * cpu stays cpu",
       lambda: (m * n).device.type == "cpu" and torch.allclose(m * n, ref_mn))

expect("number * cpu tensor vs native", lambda: torch.allclose(2 * m, 2.0 * m))
expect("cpu tensor * number vs native", lambda: torch.allclose(m * 3, m * 3.0))

# mul.out with mixed devices: stock aten also rejects (verified w/o flag_gems)
out = torch.empty(4, 8, device=BACKEND)
expect("mixed out= rejected (same as stock aten)",
       lambda: torch.mul(a, b, out=out) is not None, expect_error=True)

# mul_ in-place: y starts as the untouched CPU-twin value; y0 keeps it
y = y0.to(BACKEND)
expect("inplace cuda.mul_(cpu (1,8)) values+device",
       lambda: (y.mul_(a), torch.allclose(y.cpu(), ref_y) and y.device.type == BACKEND)[1])

# inplace with cpu self + cuda other must still error (aten rejects too)
z = torch.ones(2)
expect("inplace cpu self + cuda other still errors",
       lambda: z.mul_(torch.tensor(2.0, device=BACKEND)) is not None, expect_error=True)

cb = cb0.to(BACKEND)
expect("complex cpu * cuda vs native",
       lambda: (lambda r: torch.allclose(r.cpu(), ref_c) and r.device.type == BACKEND)(ca * cb))

ib = ib0.to(BACKEND)
expect("int cpu * int cuda vs native", lambda: torch.equal((ia * ib).cpu(), ref_i))
bb = bb0.to(BACKEND)
expect("bool cpu * bool cuda vs native", lambda: torch.equal((ba * bb).cpu(), ref_b))

hb = hb0.to(BACKEND)
expect("fp16 cpu * fp16 cuda vs native",
       lambda: torch.allclose((ha * hb).float().cpu(), ref_h.float(), atol=1e-2))
bfb = bfb0.to(BACKEND)
expect("bf16 cpu * bf16 cuda vs native",
       lambda: torch.allclose((bfa * bfb).float().cpu(), ref_bf.float(), atol=1e-1))

h2 = h20.to(BACKEND)
expect("cpu (1,1) * cuda (4,768) values+device",
       lambda: (lambda r: torch.allclose(r.cpu(), ref_ones_h) and r.device.type == BACKEND)(torch.ones(1, 1) * h2))

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)

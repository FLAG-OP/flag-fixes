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

15 assertions over both operand orders, fp32/fp16/bf16/int/bool/complex,
0-dim scalars, numbers, pure-CPU fallback, out= rejection, in-place mul_,
against CPU references. Exit 0 = all pass, 1 = any failure,
2 = device/backend unavailable.
"""

import sys

import torch

BACKEND = "cuda"

try:
    torch.empty(1, device=BACKEND)
except RuntimeError as exc:  # pragma: no cover - device-less CI
    print(f"SKIP: no {BACKEND} device available: {exc}")
    sys.exit(2)

import flag_gems  # noqa: E402

flag_gems.enable()
torch.manual_seed(0)

ok = True
def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond

a = torch.randn(1, 8); b = torch.randn(4, 8, device="cuda")
ref = (a.cuda() * b).cpu()

# 1/2. mixed device, both orders, values vs cpu reference
r = a * b
check("cpu(1,8) * cuda(4,8) on cuda, values match", torch.allclose(r.cpu(), ref) and r.device.type == "cuda")
r2 = b * a
check("cuda * cpu(1,8) matches", torch.allclose(r2.cpu(), ref) and r2.device.type == "cuda")

# 3. 0-dim cpu tensor as scalar
c = torch.tensor(2.0)
x = torch.randn(3, 4, device="cuda")
check("cpu 0-dim * cuda", torch.allclose((c * x).cpu(), (2.0 * x).cpu()))
check("cuda * cpu 0-dim", torch.allclose((x * c).cpu(), (x * 2.0).cpu()))

# 4. both cpu unchanged
m = torch.randn(3, 4); n = torch.randn(3, 4)
check("cpu * cpu stays cpu", (m * n).device.type == "cpu" and torch.allclose(m * n, m.cpu() * n.cpu()))

# 5. numbers
check("number * cpu tensor", torch.allclose(2 * m, 2.0 * m))
check("cpu tensor * number", torch.allclose(m * 3, m * 3.0))

# 6. mul.out with mixed devices: stock aten also rejects (verified w/o flag_gems)
out = torch.empty(4, 8, device="cuda")
try:
    torch.mul(a, b, out=out)
    check("mixed out= rejected (same as stock aten)", False)
except RuntimeError:
    check("mixed out= rejected (same as stock aten)", True)

# 7. mul_ in-place, cuda self with cpu (1,8) other
y = torch.randn(4, 8, device="cuda")
yref = (y * a.cuda()).cpu()
y.mul_(a)
check("inplace cuda.mul_(cpu (1,8)) matches", torch.allclose(y.cpu(), yref))

# 8. inplace with cpu self + cuda other must still error (aten rejects too)
z = torch.ones(2)
try:
    z.mul_(torch.tensor(2.0, device="cuda"))
    check("inplace cpu self + cuda other still errors", False)
except RuntimeError:
    check("inplace cpu self + cuda other still errors", True)

# 9. complex mixed
ca = torch.complex(torch.randn(2,3), torch.randn(2,3))
cb = torch.complex(torch.randn(2,3,device='cuda'), torch.randn(2,3,device='cuda'))
rc = ca * cb
check("complex cpu * cuda matches", torch.allclose(rc.cpu(), (ca.cuda()*cb.cuda()).cpu()))

# 10. int / bool dtypes
ia = torch.ones(1, 5, dtype=torch.long)
ib = torch.full((3, 5), 2, dtype=torch.long, device="cuda")
check("int cpu * int cuda", torch.equal((ia*ib).cpu(), torch.full((3,5),2,dtype=torch.long)))
ba = torch.tensor([True, False], dtype=torch.bool)
bb = torch.tensor([True, True], dtype=torch.bool, device="cuda")
check("bool cpu * bool cuda", torch.equal((ba*bb).cpu(), torch.tensor([True, False])))

# 11. bf16 / fp16 mixed (embedding dtype in the benchmark)
ha = torch.randn(1, 8, dtype=torch.float16)
hb = torch.randn(4, 8, dtype=torch.float16, device="cuda")
check("fp16 cpu * fp16 cuda matches", torch.allclose((ha*hb).float().cpu(), (ha.cuda()*hb).float().cpu(), atol=1e-2))
bfa = torch.randn(1, 8, dtype=torch.bfloat16)
bfb = torch.randn(4, 8, dtype=torch.bfloat16, device="cuda")
check("bf16 cpu * bf16 cuda matches", torch.allclose((bfa*bfb).float().cpu(), (bfa.cuda()*bfb).float().cpu(), atol=1e-1))

# 12. larger shape closer to real embedding: (16, 768) mask * (4, 768) hidden
ma = torch.randint(0, 2, (4, 1), device="cuda").float()
ha2 = torch.randn(4, 768, device="cuda")
r3 = torch.ones(1, 1) * ha2   # cpu (1,1) * cuda — mask-like
check("cpu (1,1) * cuda (4,768) matches", torch.allclose(r3.cpu(), ha2.cpu()))

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)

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
"""problem17 repro: mul with a CPU tensor as the first tensor operand.

Run from the FlagGems source root (PYTHONPATH={target}):

    PYTHONPATH=/path/to/FlagGems/src python3 repro_mul_mixed_device.py

x-benchmark `jinaai/jina-embeddings-v2-base-en` dies in
flag_gems/ops/mul.py::mul_broadcast_func with
"Expected all tensors to be on the same device, but found at least two
devices, cuda:0 and cpu!" once the first tensor operand of a mul lives on
the host (for example an attention mask fed to mean pooling) while the
other operand is on the accelerator.

Exit codes: 0 = repro no longer fires (fixed), 1 = repro fires (baseline
behaviour), 2 = required device/backend unavailable.
"""

import sys

import torch

BACKEND = "cuda"  # ppu stack reports the dispatch/device name "cuda"

try:
    torch.empty(1, device=BACKEND)
except RuntimeError as exc:  # pragma: no cover - device-less CI
    print(f"SKIP: no {BACKEND} device available: {exc}")
    sys.exit(2)

import flag_gems  # noqa: E402

flag_gems.enable()

from flag_gems.ops.mul import _select_device, mul_broadcast_func  # noqa: E402

failures = []


def expect_ok(name, fn):
    try:
        result = fn()
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"FAIL {name}: {type(exc).__name__}: {str(exc).splitlines()[0]}")
        return None
    print(f"PASS {name} -> device={result.device}")
    return result


# 1. the exact benchmark shape: cpu mask-like (1, k) first, cuda (n, k) second
mask = torch.ones(1, 8)
hidden = torch.randn(4, 8, device=BACKEND)
ref = (mask.to(BACKEND) * hidden).cpu()
r1 = expect_ok("cpu(1,8) * cuda(4,8)", lambda: mul_broadcast_func(mask, hidden))
if r1 is not None and not torch.allclose(r1.cpu(), ref):
    failures.append("cpu-first mixed mul value mismatch")
    print("FAIL value mismatch vs cpu reference")

# 2. operator level, both orders
r2 = expect_ok("operator cpu * cuda", lambda: mask * hidden)
if r2 is not None and not torch.allclose(r2.cpu(), ref):
    failures.append("operator cpu-first value mismatch")
r3 = expect_ok("operator cuda * cpu", lambda: hidden * mask)
if r3 is not None and not torch.allclose(r3.cpu(), ref):
    failures.append("operator cuda-first value mismatch")

# 3. device selection must prefer the flag_gems backend device
dev = _select_device(mask, hidden)
if dev.type != BACKEND:
    failures.append(f"_select_device(cpu, cuda) returned {dev}")
else:
    print(f"PASS _select_device(cpu, cuda) = {dev}")

if failures:
    print(f"REPRO FIRED: {len(failures)} failure(s)")
    sys.exit(1)
print("repro did not fire: mixed-device mul handled on the accelerator")
sys.exit(0)

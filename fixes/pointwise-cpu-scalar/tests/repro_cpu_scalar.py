#!/usr/bin/env python3
"""problem21 最小复现：CPU 0 维标量 tensor 进入 pointwise Triton kernel.

transformers 5.19.0 modeling_attn_mask_utils.py:196 的形态：

    inverted_mask = torch.tensor(1.0, dtype=dtype) - expanded_mask

torch.tensor(1.0) 是显式 CPU 0 维 tensor；原生 torch 按 TensorIterator 的
cpu-scalar 规则等价标量处理，flag_gems 修复前把 CPU 指针直接传给 Triton，
触发 ValueError: Pointer argument (at 0) cannot be accessed from Triton
(cpu tensor?)。

修复前运行：逐例抛 ValueError，退出码 1。
修复后运行：全部通过且与原生结果一致，退出码 0。
缺 flag_gems 或无设备：退出码 2（skip 不算通过）。
"""

from __future__ import annotations

import sys

import torch


def main() -> int:
    try:
        import flag_gems
    except ImportError:
        print("MISSING DEPENDENCY: flag_gems")
        return 2
    if not torch.cuda.is_available():
        print("MISSING DEVICE: torch.cuda unavailable")
        return 2

    device = torch.device("cuda:0")
    dtype = torch.float32
    mask = torch.zeros(2, 4, dtype=dtype, device=device)

    # 原生参照（enable 前）
    native_sub = torch.tensor(1.0, dtype=dtype) - mask.cpu()
    native_div = torch.tensor(2.0, dtype=dtype) / (mask.cpu() + 1.0)
    native_inplace = torch.ones(2, 4, dtype=dtype).sub_(torch.tensor(1.0))

    flag_gems.enable()
    failures = []

    cases = [
        ("sub.Tensor(cpu0, device)", lambda: torch.tensor(1.0, dtype=dtype) - mask),
        ("div.Tensor(cpu0, device)", lambda: torch.tensor(2.0, dtype=dtype) / (mask + 1.0)),
        ("sub_(device, cpu0)", lambda: torch.ones(2, 4, dtype=dtype, device=device).sub_(torch.tensor(1.0))),
    ]
    natives = [native_sub, native_div, native_inplace]

    for (name, fn), expected in zip(cases, natives):
        try:
            got = fn()
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL: {name} raised {type(exc).__name__}: {exc}")
            failures.append(name)
            continue
        if not torch.equal(got.cpu(), expected):
            print(f"FAIL: {name} value mismatch: {got.cpu()} != {expected}")
            failures.append(name)
        else:
            print(f"PASS: {name}")

    if failures:
        print(f"FAILED: {len(failures)}/{len(cases)} cases")
        return 1
    print("PASS: all repro cases fixed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

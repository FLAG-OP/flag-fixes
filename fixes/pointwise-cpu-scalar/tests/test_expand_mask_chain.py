#!/usr/bin/env python3
"""真实链路验证：transformers 5.x AttentionMaskConverter._expand_mask.

problem21 的原始 traceback 顶帧是
transformers/modeling_attn_mask_utils.py:196 _expand_mask，其中

    inverted_mask = torch.tensor(1.0, dtype=dtype) - expanded_mask

是 CPU 0 维标量 tensor 与设备张量相减的直接来源（splade-mini 走该废弃入口
触发 FutureWarning）。本脚本在 flag_gems.enable() 下直接调用该 API，与
原生结果逐位比较。

缺 transformers 或无设备：退出码 2（skip 不算通过）。
修复前：_expand_mask 内部抛 ValueError（Pointer argument ... cpu tensor?）。
修复后：与原生逐位一致。
"""

from __future__ import annotations

import sys

import torch


def make_mask(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return (torch.rand(3, 7, generator=gen) > 0.3).long()


def main() -> int:
    try:
        import transformers  # noqa: F401
        from transformers.modeling_attn_mask_utils import AttentionMaskConverter
    except ImportError:
        print("MISSING DEPENDENCY: transformers")
        return 2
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
    tgt_len = 9

    # 原生参照（CPU 上计算，enable 前）
    native_outputs = []
    for seed in (42, 43, 44):
        mask = make_mask(seed)
        native_outputs.append(
            AttentionMaskConverter._expand_mask(mask, dtype, tgt_len).cpu()
        )

    flag_gems.enable()
    failures = []
    for seed, expected in zip((42, 43, 44), native_outputs):
        mask = make_mask(seed).to(device)
        try:
            got = AttentionMaskConverter._expand_mask(mask, dtype, tgt_len)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL: seed={seed} raised {type(exc).__name__}: {exc}")
            failures.append(seed)
            continue
        got_cpu = got.cpu()
        if got_cpu.shape != expected.shape or not torch.equal(got_cpu, expected):
            print(f"FAIL: seed={seed} mismatch vs native")
            failures.append(seed)
        else:
            print(f"PASS: seed={seed} bitwise equal to native")

    if failures:
        print(f"FAILED: {len(failures)}/3 seeds")
        return 1
    print("PASS: transformers _expand_mask chain matches native")
    return 0


if __name__ == "__main__":
    sys.exit(main())

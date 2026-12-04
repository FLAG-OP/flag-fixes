#!/usr/bin/env python3
"""评审意见 1/2 的集中用例：直接调用 wrapper 的多 batch/head 广播与整行遮蔽。

评审指出的两个问题（PR f427be9d 版本上均复现）：
  1. 2D/3D mask 只 unsqueeze 补维时，广播维保留内层 stride，内核按实际
     batch/head 编号乘 stride 会越界读错 → B=2、H=3 的共享 2D mask 与按
     head 广播的 3D mask 逐元素对照参考。
  2. bool mask 用有限值 -1.0e6 做加性 bias 时，整行 False 的行 softmax
     退化为对 V 的均匀平均（输出非 0）；native bool 语义输出精确 0 →
     Q=K=0、V=1 构造下整行遮蔽行的实际值必须为 0（fp32/fp16/bf16）。

基线（评审前版本）退出码 1，修复后退出码 0。无 CUDA 退出 1。
"""

import sys

import torch

from flag_gems.ops.attention import scaled_dot_product_attention_forward as fw

fails = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not cond:
        fails.append(name)


def ref4(q, k, v, mask):
    """native 语义参考：True→0、False→-inf 加性 bias，广播到 4D 后 softmax。"""
    m = mask
    while m.dim() < 4:
        m = m.unsqueeze(0)
    if m.dtype == torch.bool:
        m = torch.where(m, 0.0, torch.tensor(float("-inf"), device=m.device))
    m = m.expand(q.shape[0], q.shape[1], q.shape[2], k.shape[2])
    return ((q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5) + m).softmax(-1) @ v


def main():
    if not torch.cuda.is_available():
        print("no CUDA device; cannot run (skip does not count as pass)")
        return 1
    torch.manual_seed(0)
    B, H, L, S, D = 2, 3, 64, 64, 32
    q = torch.randn(B, H, L, D, device="cuda:0")
    k = torch.randn(B, H, S, D, device="cuda:0")
    v = torch.randn(B, H, S, D, device="cuda:0")

    # 1a) 共享二维 bool mask，B=2/H=3
    m2d = torch.zeros(L, S, dtype=torch.bool, device="cuda:0")
    m2d[:, -3:] = True
    o, _ = fw(q, k, v, attn_mask=m2d)
    r = ref4(q, k, v, m2d)
    d = (o - r).abs().max().item() if torch.isfinite(o).all() else float("nan")
    check("bool 2D shared B2H3 vs native semantics", d < 2e-5, f"maxdiff {d:.3e}")

    # 1b) 共享二维 float mask
    f2d = torch.zeros(L, S, device="cuda:0")
    f2d[:, :-3] = float("-inf")
    o, _ = fw(q, k, v, attn_mask=f2d)
    d = (o - ref4(q, k, v, f2d)).abs().max().item()
    check("float 2D shared B2H3", d < 2e-5, f"maxdiff {d:.3e}")

    # 1c) 按 head 广播的 3D bool mask (H, L, S)，B=2
    m3d = torch.zeros(H, L, S, dtype=torch.bool, device="cuda:0")
    for h in range(H):
        m3d[h, :, h::H] = True
    o, _ = fw(q, k, v, attn_mask=m3d)
    d = (o - ref4(q, k, v, m3d)).abs().max().item() if torch.isfinite(o).all() else float("nan")
    check("bool 3D per-head B2 vs native semantics", d < 2e-5, f"maxdiff {d:.3e}")

    # 2) 整行 False：native bool 输出精确 0（Q=K=0、V=1）
    mrow = torch.ones(L, S, dtype=torch.bool, device="cuda:0")
    mrow[2, :] = False
    q0 = torch.zeros(B, H, L, D, device="cuda:0")
    k0 = torch.zeros_like(q0)
    v1 = torch.ones_like(q0)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        o, _ = fw(q0.to(dt), k0.to(dt), v1.to(dt), attn_mask=mrow)
        check(f"fully-masked row exact 0 [{dt}]",
              o[:, :, 2].abs().max().item() == 0.0,
              f"row absmax {o[:, :, 2].abs().max().item():.3e}")
        check(f"unmasked rows uniform 1 [{dt}]", o[:, :, 0, 0].min().item() == 1.0)

    # 3) 部分遮蔽 + 整行遮蔽混合：非全遮蔽行对齐参考；全遮蔽行须有限
    # （纯 softmax 公式在整行 -inf 处是 NaN，不能直接逐元素比）
    mm = torch.ones(L, S, dtype=torch.bool, device="cuda:0")
    mm[3, :] = False
    mm[:, 4:] = False
    o, _ = fw(q, k, v, attn_mask=mm)
    fin = torch.isfinite(o).all().item()
    r = ref4(q, k, v, mm)
    row_has_valid = mm.any(-1)                       # (L,) 每行是否有可见列
    sel = row_has_valid[None, None, :, None].expand_as(o)
    d = (o - r)[sel].abs().max().item() if fin else float("nan")
    check("mixed partial+row mask", fin and d < 2e-5, f"finite={fin} maxdiff {d:.3e}")

    print("FAILS:", fails if fails else "none")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""problem20 最小复现：FlagGems efficient-attention 在掩码布局下的 NaN / 错值。

在带 bug 的基线上退出码 1（复现成功），在修复后退出码 0。需要 CUDA 设备；
无设备时同样退出 1（跳过不构成通过）。

覆盖两个独立根因：
  A. 全 -inf KV tile：m_i 初始化为 -inf，首块 KV 全被 mask 时
     qk - m_ij = -inf - (-inf) = NaN 永久污染 acc。
  B. V 偏移复用 K 的 batch/head stride：K/V 布局不同（qkv unbind 出的
     非连续视图，其中一个 materialize 过）时 V 读错内存。
"""

import sys

import torch
import torch.nn.functional as F

NEEDLE_ROWS = []  # collected failure descriptions


def fail(msg):
    NEEDLE_ROWS.append(msg)


def main():
    if not torch.cuda.is_available():
        print("no CUDA device; repro cannot run (skip does not count as pass)")
        return 1

    import flag_gems

    flag_gems.enable()
    torch.manual_seed(0)
    neg = torch.tensor(float("-inf"), device="cuda:0")

    # --- A: valid columns only in the LAST KV tile (fully-masked leading tile)
    N, D = 64, 64
    q = torch.randn(1, 1, N, D, device="cuda:0")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    fm = torch.zeros(N, N, device="cuda:0")
    fm[:, -3:] = 0.0
    fm[:, :-3] = float("-inf")
    ref = ((q @ k.transpose(-2, -1)) / (D**0.5) + fm).softmax(-1) @ v
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=fm)
    if not torch.isfinite(out).all():
        fail(f"A: float -inf mask (valid cols only in last tile) produced NaN "
             f"({int(torch.isnan(out).sum())}/{out.numel()} elements)")
    elif (out - ref).abs().max().item() > 2e-5:
        fail("A: float -inf mask output deviates from reference "
             f"(maxdiff {(out - ref).abs().max().item():.3e})")

    # --- A2: bool mask converted by torch (production path, ModernBERT style)
    bm = torch.zeros(N, N, dtype=torch.bool, device="cuda:0")
    bm[:, -3:] = True
    out_b = F.scaled_dot_product_attention(q, k, v, attn_mask=bm)
    if not torch.isfinite(out_b).all():
        fail("A2: bool mask (True=attend, valid cols only in last tile) produced NaN")

    # --- B: K/V layout mismatch (non-contiguous qkv view, one of k/v materialized)
    B, H, L, Dd = 4, 12, 300, 64
    base = torch.randn(B, L, 3, H, Dd, device="cuda:0")
    qn, kn, vn = [base[:, :, i].transpose(1, 2) for i in range(3)]
    qc, kc, vc = [t.contiguous() for t in (qn, kn, vn)]
    padm = torch.ones(B, L, dtype=torch.bool, device="cuda:0")
    padm[1, 200:] = False
    padm[2, 150:] = False
    padm[3, 250:] = False
    mask4 = padm[:, None, None, :].expand(B, H, L, L)
    with torch.no_grad():
        r = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=mask4)
        o = F.scaled_dot_product_attention(qn, kc, vn, attn_mask=mask4)  # v strided
    d = (o - r).abs().max().item()
    if d > 2e-5:
        fail(f"B: k contiguous / v strided layout deviates (maxdiff {d:.3e}); "
             "V offset must not reuse K batch/head strides")
    with torch.no_grad():
        o2 = F.scaled_dot_product_attention(qn, kn, vc, attn_mask=mask4)  # k strided
    d2 = (o2 - r).abs().max().item()
    if d2 > 2e-5:
        fail(f"B2: k strided / v contiguous layout deviates (maxdiff {d2:.3e})")

    # --- C: finite float bias exponent scale (non-causal path, wrapper).
    # The kernel converts QK to the exp2 domain; a finite additive bias must
    # be applied at the natural score scale BEFORE that conversion. The
    # reviewer's construction: Q=K=0, V=[0,1], bias=[0,1] — native gives
    # softmax([0,1])·V = 0.731059; an unscaled bias gives 0.666667.
    from flag_gems.ops.attention import scaled_dot_product_attention_forward as fw
    qz = torch.zeros(1, 1, 1, 64, device="cuda:0")
    kz = torch.zeros(1, 1, 2, 64, device="cuda:0")
    vz = torch.zeros(1, 1, 2, 64, device="cuda:0")
    vz[0, 0, 1, :] = 1.0
    bz = torch.tensor([[[[0.0, 1.0]]]], device="cuda:0")
    out_c, _ = fw(qz, kz, vz, attn_mask=bz)
    got = out_c[0, 0, 0, 0].item()
    if abs(got - 0.7310586) > 1e-5:
        fail(f"C: finite bias exponent scale wrong — got {got:.6f}, "
             "native 0.731059 (bias must share the QK exponent scale)")

    if NEEDLE_ROWS:
        print("REPRO: bug present (exit 1)")
        for m in NEEDLE_ROWS:
            print("  -", m)
        return 1
    print("REPRO: all cases finite and correct (exit 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

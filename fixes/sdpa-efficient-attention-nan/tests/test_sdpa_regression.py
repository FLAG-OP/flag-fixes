#!/usr/bin/env python3
"""SDPA（efficient attention 路径）回归矩阵：掩码语义/布局/ dtype/边界。

修复目标行为（相对基线的差异项）：
  1. 浮点 -inf mask 且有效列集中在最后 KV tile：有限且与参考一致；
  2. bool mask 经 torch 生产路径转换后同上（bool 语义不再反转）；
  3. K/V 布局不一致（非连续 qkv 视图）时结果与连续布局一致；
  4. 全 mask query 行：输出有限（native 输出 0 / LSE -inf，行为对齐）；
  5. 2D/3D mask 直接调用 flag_gems wrapper 不再 IndexError；
  6. causal / 无 mask / GQA / fp16 / bf16 / fp32 不回归。
无 CUDA 时退出 1（跳过不构成通过）。
"""

import sys

import torch
import torch.nn.functional as F

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"{status}  {name}{('  ' + detail) if detail else ''}")
    if not cond:
        failures.append(name)


def ref_sdpa(q, k, v, mf):
    return ((q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5) + mf).softmax(-1) @ v


def main():
    if not torch.cuda.is_available():
        print("no CUDA device; regression cannot run (skip does not count as pass)")
        return 1
    import flag_gems

    flag_gems.enable()
    torch.manual_seed(0)
    neg = torch.tensor(float("-inf"), device="cuda:0")

    # 1/2: masked tiles, bool and float, multiple dtypes
    for dt, tol in ((torch.float32, 2e-5), (torch.float16, 2e-3), (torch.bfloat16, 2e-2)):
        B, H, L, D = 4, 12, 300, 64
        q = torch.randn(B, H, L, D, device="cuda:0", dtype=dt)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        padm = torch.ones(B, L, dtype=torch.bool, device="cuda:0")
        padm[1, 200:] = False
        padm[2, 150:] = False
        padm[3, 250:] = False
        kv = padm[:, None, None, :].expand(B, H, L, L)
        qv = padm[:, None, :, None].expand(B, H, L, L)
        mf = torch.where(kv & qv, 0.0, neg)  # pad query rows fully masked too
        with torch.no_grad():
            r = F.scaled_dot_product_attention(
                q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=mf)
            o_f = F.scaled_dot_product_attention(q, k, v, attn_mask=mf)      # strided
            o_b = F.scaled_dot_product_attention(
                q, k, v, attn_mask=(kv & qv))                                # bool path
        sel = padm[:, None, :, None].expand(B, H, L, D)
        check(f"float-mask strided finite [{dt}]", torch.isfinite(o_f).all().item())
        d = (o_f - r).abs()[sel].max().item()
        check(f"float-mask strided vs ref [{dt}]", d < tol, f"maxdiff {d:.2e}")
        check(f"bool-mask strided finite [{dt}]", torch.isfinite(o_b).all().item())
        d = (o_b - r).abs()[sel].max().item()
        check(f"bool-mask strided vs ref [{dt}]", d < tol, f"maxdiff {d:.2e}")

    # 3: K/V layout mismatches
    B, H, L, D = 4, 12, 300, 64
    base = torch.randn(B, L, 3, H, D, device="cuda:0")
    qn, kn, vn = [base[:, :, i].transpose(1, 2) for i in range(3)]
    qc, kc, vc = [t.contiguous() for t in (qn, kn, vn)]
    padm = torch.ones(B, L, dtype=torch.bool, device="cuda:0")
    padm[1, 200:] = False
    mask4 = padm[:, None, None, :].expand(B, H, L, L)
    with torch.no_grad():
        r = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=mask4)
        for name, args in (
            ("q,k strided; v cont", (qn, kn, vc)),
            ("q,v strided; k cont", (qn, kc, vn)),
            ("k,v strided; q cont", (qc, kn, vn)),
            ("all strided + float mask", (qn, kn, vn)),
        ):
            o = F.scaled_dot_product_attention(*args, attn_mask=mask4)
            check(f"layout {name}", (o - r).abs().max().item() < 2e-5)

    # 4: fully-masked query row (native returns exact 0; must not be NaN or a
    # uniform softmax over V — the reviewer's Q=K=0, V=1 construction)
    mrow = torch.ones(64, 64, dtype=torch.bool, device="cuda:0")
    mrow[3, :] = False  # row 3 fully masked
    q0 = torch.zeros(1, 1, 64, 64, device="cuda:0")
    k0 = torch.zeros_like(q0)
    v1 = torch.ones_like(q0)
    o = F.scaled_dot_product_attention(q0, k0, v1, attn_mask=mrow)
    check("fully-masked row exact 0 [fp32]", o[0, 0, 3].abs().max().item() == 0.0,
          f"row absmax {o[0, 0, 3].abs().max().item():.3e}")
    check("fully-masked row neighbors 1", o[0, 0, 0, 0].item() == 1.0)
    for dt in (torch.float16, torch.bfloat16):
        o = F.scaled_dot_product_attention(q0.to(dt), k0.to(dt), v1.to(dt), attn_mask=mrow)
        check(f"fully-masked row exact 0 [{dt}]",
              o[0, 0, 3].abs().max().item() == 0.0,
              f"row absmax {o[0, 0, 3].abs().max().item():.3e}")
    fm4 = torch.zeros(64, 64, device="cuda:0")
    fm4[3, :] = float("-inf")
    q2 = torch.randn(1, 1, 64, 64, device="cuda:0")
    k2 = torch.randn_like(q2)
    v2 = torch.randn_like(q2)
    o = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=fm4)
    check("fully-masked row finite (native-aligned)", torch.isfinite(o).all().item())

    # 4b: multi-batch/head broadcast masks through the wrapper directly.
    from flag_gems.ops.attention import scaled_dot_product_attention_forward as fw
    # A 2D (L,S) mask is shared by all batch/head; a 3D (H,L,S) mask is
    # broadcast over batch. The kernel indexes all four dims, so the wrapper
    # must expand broadcast dims to zero strides or batch>1/head>1 reads OOB.
    Bb, Hb, Lb, Sb, Db = 2, 3, 64, 64, 32
    qb = torch.randn(Bb, Hb, Lb, Db, device="cuda:0")
    kb = torch.randn(Bb, Hb, Sb, Db, device="cuda:0")
    vb = torch.randn(Bb, Hb, Sb, Db, device="cuda:0")

    def ref4(mask):
        m = mask
        while m.dim() < 4:
            m = m.unsqueeze(0)
        if m.dtype == torch.bool:
            m = torch.where(m, 0.0, torch.tensor(float("-inf"), device=m.device))
        m = m.expand(Bb, Hb, Lb, Sb)
        return ((qb @ kb.transpose(-2, -1)) / (Db**0.5) + m).softmax(-1) @ vb

    m2d = torch.zeros(Lb, Sb, dtype=torch.bool, device="cuda:0")
    m2d[:, -3:] = True
    o, _ = fw(qb, kb, vb, attn_mask=m2d)
    check("wrapper bool 2D shared B2H3", (o - ref4(m2d)).abs().max().item() < 2e-5,
          f"maxdiff {(o - ref4(m2d)).abs().max().item():.2e}")
    f2d = torch.zeros(Lb, Sb, device="cuda:0")
    f2d[:, :-3] = float("-inf")
    o, _ = fw(qb, kb, vb, attn_mask=f2d)
    check("wrapper float 2D shared B2H3", (o - ref4(f2d)).abs().max().item() < 2e-5)
    m3d = torch.zeros(Hb, Lb, Sb, dtype=torch.bool, device="cuda:0")
    for h in range(Hb):
        m3d[h, :, h::Hb] = True
    o, _ = fw(qb, kb, vb, attn_mask=m3d)
    check("wrapper bool 3D per-head B2", (o - ref4(m3d)).abs().max().item() < 2e-5,
          f"maxdiff {(o - ref4(m3d)).abs().max().item():.2e}")

    # 4c: finite positive/negative bias must share the QK exponent scale
    # (reviewer: Q=K=0, V=[0,1], bias=[0,1] → native 0.731059, unscaled 0.666667)
    qz = torch.zeros(1, 1, 1, 64, device="cuda:0")
    kz = torch.zeros(1, 1, 2, 64, device="cuda:0")
    vz = torch.zeros(1, 1, 2, 64, device="cuda:0")
    vz[0, 0, 1, :] = 1.0
    bz = torch.tensor([[[[0.0, 1.0]]]], device="cuda:0")
    o, _ = fw(qz, kz, vz, attn_mask=bz)
    got = o[0, 0, 0, 0].item()
    check("finite bias exponent scale (0.731059)", abs(got - 0.7310586) < 1e-5,
          f"got {got:.6f}")
    fb2d = torch.randn(Lb, Sb, device="cuda:0") * 2.0
    o, _ = fw(qb, kb, vb, attn_mask=fb2d)
    att = (qb @ kb.transpose(-2, -1)) / (Db**0.5) + fb2d
    r = att.softmax(-1) @ vb
    d = (o - r).abs().max().item() if torch.isfinite(o).all() else float("nan")
    check("wrapper float ±bias 2D shared B2H3", d < 2e-5, f"maxdiff {d:.3e}")

    # 4d: non-broadcastable mask dims are rejected before the kernel
    try:
        bad = torch.zeros(5, Lb, Sb, device="cuda:0")
        fw(qb, kb, vb, attn_mask=bad)
        check("non-broadcastable mask rejected", False, "no error raised")
    except ValueError:
        check("non-broadcastable mask rejected", True)

    # 4e: masks with more than 4 dims are rejected before the kernel
    # (reviewer round 4: (1,1,2,2,2) 5D mask against (1,1,2,2) attention —
    # torch native rejects it; the wrapper must too, before kernel launch)
    m5 = torch.ones(1, 1, Lb, Sb, Sb, dtype=torch.bool, device="cuda:0")
    try:
        fw(qb, kb, vb, attn_mask=m5)
        check("5D mask rejected", False, "no error raised")
    except ValueError:
        check("5D mask rejected", True)


    # 5: 2D/3D masks through the flag_gems wrapper directly
    m2d = torch.zeros(64, 64, device="cuda:0")
    m2d[:, -10:] = 0.0
    m2d[:, :-10] = float("-inf")
    r2 = ref_sdpa(q2, k2, v2, m2d)
    try:
        o2, _ = fw(q2, k2, v2, attn_mask=m2d)
        check("2D mask direct op", (o2 - r2).abs().max().item() < 2e-5)
    except Exception as e:  # IndexError on baseline
        check("2D mask direct op", False, repr(e))
    try:
        o3, _ = fw(q2, k2, v2, attn_mask=m2d.unsqueeze(0))
        check("3D mask direct op", (o3 - r2).abs().max().item() < 2e-5)
    except Exception as e:
        check("3D mask direct op", False, repr(e))
    mb = torch.zeros(64, 64, dtype=torch.bool, device="cuda:0")
    mb[:, -10:] = True
    try:
        ob, _ = fw(q2, k2, v2, attn_mask=mb)
        rb = ref_sdpa(q2, k2, v2, torch.where(mb, 0.0, neg))
        check("2D bool mask direct op (True=attend)",
              (ob - rb).abs().max().item() < 2e-5)
    except Exception as e:
        check("2D bool mask direct op (True=attend)", False, repr(e))

    # 6: causal / no-mask regression (must be unchanged)
    o = F.scaled_dot_product_attention(qc, kc, vc, is_causal=True)
    att = (qc @ kc.transpose(-2, -1)) / (D**0.5)
    maskc = torch.tril(torch.ones(L, L, device="cuda:0")).logical_not()
    r = att.masked_fill(maskc, float("-inf")).softmax(-1) @ vc
    check("causal no-mask", (o - r).abs().max().item() < 2e-5)
    o = F.scaled_dot_product_attention(qc, kc, vc)
    check("no mask", (o - att.softmax(-1) @ vc).abs().max().item() < 2e-5)

    print(f"\n{'ALL PASS' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

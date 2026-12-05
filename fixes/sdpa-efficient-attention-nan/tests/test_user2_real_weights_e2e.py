#!/usr/bin/env python3
"""真实权重 deepvk/USER2-base 端到端验证（problem20 原始 workload）。

problem20 症状：deepvk/USER2-base 特征提取在 flag_gems.enable() 后
mean-pooling 特征 100% NaN（3072/3072 = 4x300x768），关闭后正常。

验证命令（回归时自动失败——NaN/Inf/shape 断言任一不满足即非零退出）：

  python3 test_user2_real_weights_e2e.py gems
      # flag_gems.enable() 后特征必须 shape=(4,768) 且 0 NaN / 0 Inf

三版本对照（flag_gems 无 disable()，on/off 须独立进程）：

  1) python3 test_user2_real_weights_e2e.py native  /tmp/u2_native.pt
     # 不启用 flag_gems，保存参考特征
  2) python3 test_user2_real_weights_e2e.py gems /tmp/u2_fixed.pt \
         --ref /tmp/u2_native.pt
     # 修复版：clean 断言 + 与参考逐行 cosine >= 0.9999999、maxdiff <= 5e-4
  3) PYTHONPATH=<未打补丁 v5.4.0 源码树> \
     python3 test_user2_real_weights_e2e.py gems /tmp/u2_baseline.pt \
         --expect all-nan
     # 基线留档：断言特征 100% NaN（若基线意外变干净则失败）

权重从本地 HF 缓存加载（local_files_only）。任何断言失败打印 FAIL 并以
退出码 1 结束。
"""

import sys
import time

import torch

MODEL = "deepvk/USER2-base"
EXPECTED_SHAPE = (4, 768)

# 4 条长度不一的俄语文本，padding 到 300 后产生大量 pad 列——与 problem20
# 复现脚本同构（sliding_window 128 + 右 padding 触发全 -inf KV tile）。
TEXTS = [
    "Сервис превзошёл все ожидания: курьер приехал раньше срока, товар "
    "качественный, упаковка аккуратная. Обязательно закажу здесь ещё!",
    "Плохо.",
    "Доставка заняла два дня, оплата прошла без проблем, менеджер "
    "оперативно ответил на все вопросы по гарантии и возврату. Рекомендую "
    "этот магазин друзьям и коллегам.",
    "Не работает.",
]


def fail(msgs):
    for m in msgs:
        print("FAIL:", m)
    print("E2E FAIL")
    return 1


def main():
    argv = sys.argv[1:]
    mode = argv.pop(0) if argv else "gems"
    out_path = None
    ref_path = None
    expect = "clean"
    max_diff = 5e-4
    min_cos = 0.9999999
    it = iter(argv)
    for a in it:
        if a == "--ref":
            ref_path = next(it)
        elif a == "--expect":
            expect = next(it)
        elif a == "--max-diff":
            max_diff = float(next(it))
        elif a == "--min-cos":
            min_cos = float(next(it))
        elif out_path is None:
            out_path = a
    if expect not in ("clean", "all-nan"):
        print(f"FAIL: unknown --expect {expect!r} (use clean|all-nan)")
        return 1
    if mode not in ("native", "gems"):
        print(f"FAIL: unknown mode {mode!r} (use native|gems)")
        return 1

    if not torch.cuda.is_available():
        print("no CUDA device; e2e cannot run (skip does not count as pass)")
        return 1
    try:
        from transformers import AutoModel, AutoTokenizer
    except Exception as e:
        print("transformers unavailable:", e)
        return 1

    import flag_gems

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, local_files_only=True).cuda().eval()
    enc = tok(
        TEXTS,
        padding="max_length",
        max_length=300,
        truncation=True,
        return_tensors="pt",
    )
    enc = {k: v.cuda() for k, v in enc.items()}
    pad_ratio = 1 - enc["attention_mask"].sum(1) / enc["attention_mask"].shape[1]
    print("pad ratio per row:", [round(x, 3) for x in pad_ratio.tolist()])

    def extract():
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1)

    if mode == "gems":
        flag_gems.enable()

    f = extract()  # warmup
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    f = extract()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    print(f"mode          : {mode} (expect {expect})")
    print(f"feature shape : {tuple(f.shape)}")
    print(f"NaN           : {int(torch.isnan(f).sum())}/{f.numel()}")
    print(f"Inf           : {int(torch.isinf(f).sum())}/{f.numel()}")
    print(f"forward time  : {dt * 1000:.1f} ms")

    bad = []
    if tuple(f.shape) != EXPECTED_SHAPE:
        bad.append(f"shape {tuple(f.shape)} != expected {EXPECTED_SHAPE}")
    n_nan = int(torch.isnan(f).sum())
    n_inf = int(torch.isinf(f).sum())
    if expect == "clean":
        if n_nan:
            bad.append(f"NaN {n_nan}/{f.numel()} (expected 0)")
        if n_inf:
            bad.append(f"Inf {n_inf}/{f.numel()} (expected 0)")
    else:  # all-nan（未修复基线留档）
        if n_nan != f.numel():
            bad.append(f"NaN {n_nan}/{f.numel()} (expected all NaN)")
        if n_inf:
            bad.append(f"Inf {n_inf}/{f.numel()} (expected 0)")

    if ref_path is not None:
        # 注意：gems 模式下对照运算发生在 flag_gems.enable() 之后，
        # ref 必须与结果同设备（CPU 张量无法进入 Triton 内核）。
        ref = torch.load(ref_path)["features"].to(f.device)
        if tuple(ref.shape) != tuple(f.shape):
            bad.append(f"ref shape {tuple(ref.shape)} != {tuple(f.shape)}")
        else:
            import torch.nn.functional as Fn

            diff = (f - ref).abs().max().item()
            cos = Fn.cosine_similarity(f, ref, dim=-1)
            print(f"vs ref maxdiff: {diff:.3e}")
            print(f"vs ref cosine : min {cos.min().item():.8f}")
            if diff > max_diff:
                bad.append(f"maxdiff {diff:.3e} > tol {max_diff:.1e}")
            if cos.min().item() < min_cos:
                bad.append(
                    f"min cosine {cos.min().item():.8f} < {min_cos}"
                )

    if bad:
        return fail(bad)

    if out_path:
        torch.save(
            {"features": f.cpu(), "attention_mask": enc["attention_mask"].cpu()},
            out_path,
        )
        print("features saved:", out_path)
    print("E2E PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""真实权重 deepvk/USER2-base 端到端验证（problem20 原始 workload）。

problem20 症状：deepvk/USER2-base 特征提取在 flag_gems.enable() 后
mean-pooling 特征 100% NaN（921600/921600 = 4x300x768），关闭后正常。

用法（flag_gems 无 disable()，on/off 对照须用独立进程）：
  python3 test_user2_real_weights_e2e.py native [out.pt]  # 不启用 flag_gems
  python3 test_user2_real_weights_e2e.py gems   [out.pt]  # flag_gems.enable()
                                                # 配合 PYTHONPATH 指向基线/修复版源码树

打印特征 shape、NaN/Inf 数量与单次前向耗时；out.pt 保存特征与 attention
mask，供跨进程 maxdiff 对照。权重从本地 HF 缓存加载（local_files_only）。
"""

import sys
import time

import torch

MODEL = "deepvk/USER2-base"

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


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "gems"
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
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

    f = extract()  # warmup / 被记录的结果
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    f = extract()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    print(f"mode          : {mode}")
    print(f"feature shape : {tuple(f.shape)}")
    print(f"NaN           : {int(torch.isnan(f).sum())}/{f.numel()}")
    print(f"Inf           : {int(torch.isinf(f).sum())}/{f.numel()}")
    print(f"forward time  : {dt * 1000:.1f} ms")
    if out_path:
        torch.save(
            {"features": f.cpu(), "attention_mask": enc["attention_mask"].cpu()},
            out_path,
        )
        print("features saved:", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

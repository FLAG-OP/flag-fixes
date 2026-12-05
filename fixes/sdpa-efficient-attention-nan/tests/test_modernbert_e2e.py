#!/usr/bin/env python3
"""端到端验证：ModernBERT（sliding_window + padding）特征不再 NaN。

problem20 的原始症状：随机权重 ModernBERT（hidden 768、4 层、
sliding_window 128、带 padding 的 batch (4, 300)），flag_gems.enable() 后
mean-pooling 特征 100% NaN；关闭后正常。修复后两者应一致到浮点噪声量级。

不依赖真实 deepvk/USER2-base 权重（随机权重足以触发同一注意力路径）；
需要 CUDA 与 transformers。无设备时退出 1（跳过不构成通过）。
"""

import sys

import torch

MODEL_KW = dict(
    hidden_size=768,
    intermediate_size=1152,
    num_hidden_layers=4,
    num_attention_heads=12,
    sliding_window=128,
    max_position_embeddings=8192,
    global_attn_every_n_layers=3,
    vocab_size=50368,
)


def main():
    if not torch.cuda.is_available():
        print("no CUDA device; e2e cannot run (skip does not count as pass)")
        return 1
    try:
        from transformers import ModernBertConfig, ModernBertModel
    except Exception as e:
        print("transformers unavailable:", e)
        return 1

    import flag_gems

    cfg = ModernBertConfig(**MODEL_KW)
    torch.manual_seed(0)
    model = ModernBertModel(cfg).cuda().eval()
    toks = torch.randint(10, 50000, (4, 300), device="cuda:0")
    attn = torch.ones_like(toks)
    attn[1, 200:] = 0
    attn[2, 150:] = 0
    attn[3, 250:] = 0

    with torch.no_grad():
        h_off = model(input_ids=toks, attention_mask=attn).last_hidden_state
    m = attn.unsqueeze(-1).to(h_off.dtype)
    f_off = (h_off * m).sum(1) / m.sum(1)
    nan_off = int(torch.isnan(f_off).sum())

    flag_gems.enable()
    with torch.no_grad():
        h_on = model(input_ids=toks, attention_mask=attn).last_hidden_state
    f_on = (h_on * m).sum(1) / m.sum(1)
    nan_on = int(torch.isnan(f_on).sum())
    diff = (f_on - f_off).abs().max().item()

    print(f"features flag_gems off: NaN {nan_off}/{f_off.numel()}")
    print(f"features flag_gems on : NaN {nan_on}/{f_on.numel()}")
    print(f"maxdiff off vs on     : {diff:.3e}")

    ok = nan_off == 0 and nan_on == 0 and diff < 1e-3
    print("E2E", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

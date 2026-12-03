# Validation

日期：2026-12-03。设备：PPU-ZW810E 单卡。环境：python 3.12、torch
2.11.0+v0.1.0.ppu、flag_gems 5.4.0+g0d95c2092（attention.py 与上游 tag
v5.4.0 = commit 6ed2f3907… 逐字节相同）、transformers 5.19.0、triton ppu
(flagtree) 后端。

## 结论

问题20 症状（flag_gems on 时特征全 NaN）消除；掩码 SDPA 各边界用例与
native/参考一致。**本报告为本地验证，平台验收未做，不提升
hardware_status。**

## 1. patch 一致性（level: source）

| 项 | 结果 |
|---|---|
| `git apply --check`（基线 = tag v5.4.0 的 attention.py） | pass |
| apply 后与 after_source 快照逐字节比较 | pass（cmp 一致） |
| before sha256 | `483ad9e880f223b4341ff6f427fe7504501dace5405efa07bffd4cb59af2eda9` |
| after sha256 | `634367d42aed64ed29a36f45724595bb0431beb55af7e0bdd6a09f2e50df3a3b` |
| patch sha256 | `1a0cc2baf5d443b54b9b08045bf09e5a6da225baa436b8a8746a5df3696c187d` |

## 2. 复现（level: repro）

`tests/repro_masked_tile_nan.py`，`PYTHONPATH` 指向打补丁/未打补丁的
flag_gems 源码树：

| 目标 | 退出码 | 输出 |
|---|---|---|
| 基线（预期失败） | 1 | A: NaN 4096/4096；A2: NaN；B: maxdiff 1.466e+00；B2: maxdiff 1.131e+00（`results/repro_baseline.log`） |
| 修复后 | 0 | 全部有限且与参考一致（`results/repro_fixed.log`） |

用例覆盖：A 浮点 -inf mask 且有效列仅在最后 KV tile；A2 同布局 bool mask
（torch 生产转换路径）；B k 连续/v strided；B2 k strided/v 连续（均带
padding mask，batch 4）。

## 3. 回归矩阵（level: regression）

`tests/test_sdpa_regression.py`，修复后 22/22 PASS（exit 0，
`results/regression_fixed.log`）：

- fp32/fp16/bf16 × float/bool mask，生产式 4D bool（含 pad query 行全
  mask），strided 输入：有限性 + 与参考 maxdiff（fp32 0、fp16 1.22e-04、
  bf16 9.77e-04，均低于各自容差）；
- K/V 布局 4 组合（q,k strided+v cont / q,v strided+k cont / k,v
  strided+q cont / 全 strided+float mask）：maxdiff 0；
- 全 mask query 行：输出有限（native 对齐）；
- 2D float / 3D float / 2D bool mask 直接调用 wrapper：不再 IndexError，
  与参考一致；
- causal、无 mask：与参考一致（路径行为不变）。

## 4. 端到端（level: e2e）

`tests/test_modernbert_e2e.py`（随机权重 ModernBERT：hidden 768、4 层、
sliding_window 128、global_attn_every_n_layers=3、batch (4,300) 右
padding，与 problem20 复现脚本同构）：

| 指标 | 基线 | 修复后 |
|---|---|---|
| 特征 NaN（flag_gems on） | 921600/921600（problem20 症状） | **0/3072** |
| 特征 on/off maxdiff | — | 5.960e-07 |

原始输出：`results/e2e_modernbert_fixed.log`。逐层 hooks 追踪（诊断过程）
显示修复前 NaN 从 layer0 的 pad 行开始随残差流扩散；修复后 hidden 有效位
置 on/off maxdiff 5.13e-06。

## 5. 未做 / 阻断（保持 draft 的原因）

- 真实 deepvk/USER2-base 权重下载失败（HF 镜像 503/超时），e2e 用随机权重
  同构复现；两者触发同一 SDPA 路径与 mask 构造，但严格说不是同一模型
  数值验收。
- 平台整模型训练/推理验收、多卡、更大 batch 未做。
- backward kernel（`scaled_dot_product_efficient_attention_backward`）不支持
  attn_mask 为预存限制，本修复不触及；含 mask 的训练反向仍走 native。
- fp8 路径、math/cudnn/flash 后端未验证（本机未派发到）。
- 相关上游 issue flagos-ai/FlagGems#6959 的环境（jina-embeddings-v5，
  flag_gems master）未复测本修复；症状同类，根因可能部分重叠。

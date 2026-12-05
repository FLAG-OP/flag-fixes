# Validation

日期：2026-12-03（首轮）；评审修订复验：2026-12-04/05（共六轮）。设备：PPU-ZW810E 单
卡。环境：python 3.12、torch 2.11.0+v0.1.0.ppu、flag_gems
5.4.0+g0d95c2092（attention.py 与上游 tag v5.4.0 = commit 6ed2f3907… 逐
字节相同）、transformers 5.19.0、triton ppu (flagtree) 后端。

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
| after sha256 | `187b0e8ab861063ac9b36303fa18ce3b127fb898796c287ba2f0e8c20b727fe8` |
| patch sha256 | `c4576e75693eb2d6744e0ea253358eadc5cb40aa80ea74414ec33b6d6a02e986` |

> 评审修订（2026-12-04/05）后重新生成：第一版 after sha256 为
> `634367d4…`、patch `1a0cc2ba…`（PR f427be9d）；第二轮 after
> `8457a4e5…`、patch `b54fa11b…`（b38ce829）；第三轮 after `b26d8a62…`、
> patch `5a1d7d12…`（a1c23a6f）。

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

`tests/test_sdpa_regression.py`，修复后 33/33 PASS（exit 0，
`results/regression_fixed.log`）：

- fp32/fp16/bf16 × float/bool mask，生产式 4D bool（含 pad query 行全
  mask），strided 输入：有限性 + 与参考 maxdiff（fp32 0、fp16 1.22e-04、
  bf16 9.77e-04，均低于各自容差）；
- K/V 布局 4 组合（q,k strided+v cont / q,v strided+k cont / k,v
  strided+q cont / 全 strided+float mask）：maxdiff 0；
- 全 mask query 行：Q=K=0、V=1 构造下输出精确 0.0（fp32/fp16/bf16），
  未遮蔽行为精确 1；float -inf mask 全 mask 行有限（native 对齐）；
- wrapper 直接调用，B=2/H=3 广播：共享 2D bool（maxdiff 4.77e-07）、
  共享 2D float、按 head 广播 3D bool（maxdiff 5.96e-07）；
- ±有限 bias 2D 广播 B2H3：与 native 语义逐元素 maxdiff 1.67e-06；
  评审构造（Q=K=0、V=[0,1]、bias=[0,1]）输出 0.7310586 精确对齐 native；
- 不可广播维度（如 mask batch=5 vs B=2）进入内核前 ValueError 拒绝；
- 超过 4 维的 mask（评审第四轮构造 (1,1,2,2,2) vs (1,1,2,2)）：进入内核
  前 ValueError 拒绝（native 亦 RuntimeError 拒绝）；
- 2D float / 3D float / 2D bool mask 直接调用 wrapper：不再 IndexError，
  与参考一致；
- causal、无 mask：与参考一致（路径行为不变）。

## 3b. 评审回复验证（PR21 评审意见 1/2，level: regression）

`tests/review_broadcast_and_rowmask.py` 直接调用 wrapper：

| 用例 | PR f427be9d（评审前） | 修复后 |
|---|---|---|
| bool 2D shared，B=2/H=3 | maxdiff **2.483**（越界读错） | 1.431e-06 |
| float 2D shared，B=2/H=3 | maxdiff **2.568** | 1.431e-06 |
| bool 3D per-head，B=2 | maxdiff **0.980** | 2.146e-06 |
| 整行 False，Q=K=0、V=1 [fp32] | 行输出 **1.0**（均匀平均，native 为 0） | 精确 **0.0** |
| 整行 False [fp16] | 行输出 **NaN** | 精确 **0.0** |
| 整行 False [bf16] | 行输出 **1.0** | 精确 **0.0** |
| 混合部分+整行遮蔽 | NaN | 有限；非全遮蔽行 maxdiff 1.79e-06 |

PPU 原生对照（flag_gems 未启用，`F.scaled_dot_product_attention` bool
mask，Q=K=0、V=1）：全遮蔽行 **0.0**、未遮蔽行 **1.0**——修复后 wrapper
与其一致。原始输出：`results/review_cases_pr_version.log`（exit 1）、
`results/review_cases_fixed.log`（exit 0）。

说明：纯 softmax 参考公式在整行 -inf 处为 NaN，混合用例对非全遮蔽行比较、
全遮蔽行单独断言有限且为精确 0。

## 3c. 评审第三轮复验（有限 bias 指数尺度，level: regression / repro）

`tests/repro_masked_tile_nan.py` 用例 C（评审构造：2 keys、Q=K=0、
V=[0,1]、bias=[0,1]）：

| 目标 | 输出 | 退出码 |
|---|---|---|
| 原始基线 v5.4.0 | **0.666667**（native 0.731059） | 1（5/5 用例失败，含 A/A2/B/B2/C） |
| PR b38ce829（第二轮修订版） | **0.666667** | 1（仅 C 失败，`results/repro_pr_version.log`） |
| 本轮修复后 | **0.7310586**（精确对齐 native） | 0（`results/repro_fixed.log`） |

`tests/test_sdpa_regression.py` 新增：随机 ±有限 bias 2D 广播 B2H3 逐
元素对照（maxdiff 1.67e-06）；不可广播维度前置拒绝（ValueError）。

> 该 bug 预存于上游非因果路径（非本轮 patch 引入），0/-inf bias 因
> exp2(±inf) 两种尺度等价而完全掩盖；有限 bias（alibi、T5/相对位置 bias
> 类）均受影响。

## 3d. 评审第四轮复验（超过四维的 mask，level: regression）

评审指出 wrapper 预检只遍历前四个维度：5D mask 的预检通过、expand 目标
取自 mask 自身 shape 使多余维度被保留，而内核只消费四个 stride——
a1c23a6f 上评审构造 (1,1,2,2,2) mask 对 (B,H,L,S)=(1,1,2,2) **静默进入
内核**（native 为 RuntimeError 拒绝）。修复：进入内核前拒绝 dim>4 的
mask（ValueError，含 mask shape 信息）。

| 目标 | 行为 |
|---|---|
| native torch（CPU/PPU） | RuntimeError 拒绝 |
| PR a1c23a6f（评审前） | **静默接受**，直接进入内核编译/启动 |
| 修复后 | **ValueError**（内核启动前） |

5D/6D 拒绝、2D/3D/4D 正常路径不受影响；原始输出：
`results/review5d_pr_version.log`。`tests/test_sdpa_regression.py` 新增
用例 4e 后 33/33 PASS（`results/regression_fixed.log`）。

## 4. 端到端（level: e2e）

`tests/test_modernbert_e2e.py`（随机权重 ModernBERT：hidden 768、4 层、
sliding_window 128、global_attn_every_n_layers=3、batch (4,300) 右
padding，与 problem20 复现脚本同构）：

| 指标 | 基线 | 修复后 |
|---|---|---|
| 特征 NaN（flag_gems on） | 921600/921600（problem20 症状） | **0/3072** |
| 特征 on/off maxdiff | — | 5.811e-07 |

原始输出：`results/e2e_modernbert_fixed.log`。逐层 hooks 追踪（诊断过程）
显示修复前 NaN 从 layer0 的 pad 行开始随残差流扩散；修复后 hidden 有效位
置 on/off maxdiff 5.13e-06。

## 4b. 真实权重 deepvk/USER2-base 端到端（level: e2e，problem20 原始 workload）

`tests/test_user2_real_weights_e2e.py`：真实权重（HF 缓存
model.safetensors 596,070,136 字节，ModernBertModel）+ 4 条长度不一的
俄语文本，padding=max_length 300（pad 比例 0.877–0.983），mean-pooling
特征提取——problem20 的原始 workload。三版本各自独立进程
（flag_gems 无 disable()）：native 不启用；baseline 为未打补丁 v5.4.0
源码树 + enable；fixed 为本 PR 修复后 + enable。

| 指标 | native | baseline v5.4.0 + flag_gems | fixed（本 PR）+ flag_gems |
|---|---|---|---|
| 特征 shape | (4, 768) | (4, 768) | (4, 768) |
| NaN | 0/3072 | **3072/3072（problem20 症状完整复现）** | **0/3072** |
| Inf | 0/3072 | 0/3072 | 0/3072 |
| vs native maxdiff | — | 全 NaN（cosine=nan） | **9.032e-05**（特征范围 ±4.89，mean \|diff\| 7.79e-06） |
| cosine（逐行） | 1 | nan | **≥ 0.99999994** |
| 单次前向耗时 | 16.9 ms | 84.3 ms | 85.2 ms |

原始输出：`results/user2_real_weights_e2e.log`。maxdiff 9.0e-05 为
flag_gems 整栈替换（SDPA + layernorm/gelu/addmm 等）经全模型多层放大的
综合结果，嵌入逐行余弦相似度 ≥ 0.99999994；随机权重 ModernBERT 同构
对照（4 层）为 5.811e-07（见第 4 节）。

**脚本含自动断言（评审第六轮要求收紧）**：`gems` 模式（验证命令默认）
断言 shape=(4,768)、NaN=0、Inf=0；`--ref` 另断言逐行 cosine ≥
0.9999999、maxdiff ≤ 5e-4；任一不满足即打印 FAIL 并 **exit 1**（负向
自测：`--max-diff 1e-9` 时 exit 1，见日志末尾）。基线留档用
`--expect all-nan`（断言 100% NaN，基线若意外变干净也会失败）。
三版本对照日志（native / 基线 / 修复）完整保留在同一文件。

## 5. 未做 / 阻断（保持 draft 的原因）

- **真实权重已补齐**（评审第五轮建议 1）：deepvk/USER2-base 真实权重
  于 2026-12-05 下载成功（此前 HF 镜像 503/超时阻塞，见 git 历史），原始
  workload 三版本对照见第 4b 节：基线 3072/3072 全 NaN（症状复现）、修复
  后 0/3072 且与 native cosine ≥ 0.99999994。
- **平台部署验收未做**：本报告全部为 PPU-ZW810E 单卡本地验证，
  `hardware_status=unverified` 不因此提升；多卡、更大 batch 未测。
- 平台整模型训练/推理验收、多卡、更大 batch 未做。
- backward kernel（`scaled_dot_product_efficient_attention_backward`）不支持
  attn_mask 为预存限制，本修复不触及；含 mask 的训练反向仍走 native。
- fp8 路径、math/cudnn/flash 后端未验证（本机未派发到）。
- 相关上游 issue flagos-ai/FlagGems#6959 的环境（jina-embeddings-v5，
  flag_gems master）未复测本修复；症状同类，根因可能部分重叠。

# FlagGems SDPA（efficient attention）掩码下 NaN 与错值修复

- ID：`sdpa-efficient-attention-nan`
- 状态：draft（未具备部署资格）
- 负责人：待定
- 上游 issue/PR：相关 issue [flagos-ai/FlagGems#6959](https://github.com/flagos-ai/FlagGems/issues/6959)（PPU 上 jina-embeddings-v5 批量编码 40.6% NaN，同算子同症状，未定位到本修复的根因）
- 受影响对象：`flag_gems/ops/attention.py` 的 `_attn_fwd_inner` / `_attn_fwd`（Triton 前向内核）与 `scaled_dot_product_attention_forward`（wrapper），目标包 flag_gems @ v5.4.0（commit `6ed2f3907…`）
- 后端：thead（PPU-ZW810E 实测）；改动本身是后端无关的 Triton 代码

## 问题与修复后行为

**问题（problem20）**：deepvk/USER2-base 特征提取，`flag_gems.enable()` 后
mean-pooling 特征 921600/921600 **全 NaN**，关闭后正常。随机权重
ModernBERT（sliding_window=128 + 右 padding 的 batch）即可复现，路径落在
`_scaled_dot_product_efficient_attention`。

**根因（四个，全部位于 `src/flag_gems/ops/attention.py`）**：

| # | 根因 | 症状 | 触发条件 |
|---|---|---|---|
| A | `_attn_fwd_inner`：`m_i` 初始化 -inf，首个 KV tile 整块被 mask 时 `qk - m_ij = -inf - (-inf) = NaN`，永久污染 acc | NaN | 浮点 0/-inf 加性 mask（含 torch 把 bool mask 转换后的生产路径），有效 KV 列集中在尾部 tile（sliding window、padding、前缀 mask） |
| B | `_attn_fwd`：V_block_ptr 复用 K 的 batch/head stride 计算 `kv_offset` | 错值（batch 0 侥幸正确） | K/V 布局不同——`Wqkv(h).view(B,L,3,H,D).unbind` 的非连续视图，其中一个被 materialize |
| C | wrapper：bool mask `to(dtype) * -1.0e6` 语义反转（True=attend 被当成被 mask；有限值 bias 还使整行 False 的行 softmax 退化为对 V 的均匀平均）；2D/3D mask 未升维；只补维不 expand 时广播维保留内层 stride，B/H>1 越界读取 | 错值 / IndexError / 越界 | 直接调用 flag_gems wrapper（不经 torch 生产转换路径） |
| D | epilogue：全 mask query 行 `l_i=0`，`log2(0)`、`acc/0` → NaN | NaN | transformers 把 pad query 行整行 mask 成 -inf |
| E | 非因果分支：QK 先乘 `qk_scale*LOG2E` 转入 exp2 域，再加自然尺度的有限浮点 bias——指数尺度错位 | 有限 bias 偏离 native（评审构造 0.666667 vs 0.731059） | 任何有限非零加性 bias（alibi、T5/相对位置 bias 类）；0/-inf mask 因 exp2(±inf) 两种尺度等价而完全掩盖 |

**修复后行为**：全 -inf tile 与全 mask 行不再产生 NaN（全 mask 行输出精确
0，对齐 native bool 语义）；K/V 任意布局组合结果与连续布局一致；bool mask
转 0/-inf 加性 bias（torch convert_boolean_attn_mask 语义），整行遮蔽行
fp32/fp16/bf16 均输出精确 0；有限浮点 bias 与 QK 同一指数尺度进入
softmax（与 native 逐元素一致）；2D/3D mask 可用且广播维 expand 到真实
网格、不可广播维度及超过 4 维的 mask 前置拒绝（B/H>1 无越界）。无 mask /
causal 路径数值不变。

## 验证摘要（本机 PPU-ZW810E，draft，未做平台验收）

| 命令 | 基线 | 修复后 |
|---|---|---|
| `tests/repro_masked_tile_nan.py`（repro） | exit 1：A NaN 4096/4096、A2 NaN、B maxdiff 1.466、B2 maxdiff 1.131、C 0.666667≠0.731059 | exit 0 |
| `tests/test_sdpa_regression.py`（regression） | — | 33/33 PASS（fp32/fp16/bf16 × bool/float、4 种布局、全 mask 行精确 0、B2H3 广播、±bias 尺度、拒绝不可广播、拒绝 5D mask、causal/无 mask 回归） |
| `tests/review_broadcast_and_rowmask.py`（评审回复） | PR f427be9d 版本 exit 1（广播 maxdiff 2.48 / 整行遮蔽行 1.0） | exit 0：11/11 PASS，广播 maxdiff ≤2.15e-06，全遮蔽行精确 0 |
| `tests/test_modernbert_e2e.py`（e2e，随机权重同构） | 特征 921600/921600 NaN | NaN 0/3072，on/off maxdiff 5.81e-07 |
| `tests/test_user2_real_weights_e2e.py`（e2e，真实权重，含自动断言） | **NaN 3072/3072（problem20 症状完整复现，`--expect all-nan` 留档）** | NaN **0/3072**，vs native maxdiff 9.0e-05、cosine ≥ 0.9999999（断言，回归即 exit 1） |

原始输出在 `results/`，根因分析在 `reports/diagnosis.md`，逐条证据在
`reports/validation.md` 与 `fix.yaml`。

## mask 维度支持与预期异常（wrapper 行为，与 torch SDPA 对齐）

- **支持维度**：2D `(L, S)`、3D `(N, L, S)`、4D `(B, H, L, S)`；低维 mask
  逐维 unsqueeze 后把 size-1 的 batch/head/seq 维 expand 到真实网格
  （广播维 stride 置 0），bool mask 按 torch `convert_boolean_attn_mask`
  语义转 0/-inf 加性 bias。
- **预期异常（均在内核启动前抛出）**：超过 4 维（5D/6D…）→ `ValueError`
  （torch SDPA 本身拒绝此类输入）；某维非 1 且与真实 `(B,H,L,S)` 范围
  不匹配（不可广播，如 mask batch=5 vs B=2）→ `ValueError`。
- **原始问题复现结果**：未修复的 v5.4.0 上，随机权重同构 ModernBERT 与
  真实 deepvk/USER2-base 的 mean-pooling 特征均为 **100% NaN**
  （921600/921600 与 3072/3072）；修复后两者均为 0 NaN，真实权重对照
  native 余弦相似度 ≥ 0.99999994。

## 状态声明

`status=draft`、`deployable=false`、`hardware_status=unverified`：本条目
全部验证为 PPU-ZW810E 单卡本地验证，平台整模型部署验收未做；真实权重
端到端（原始 workload）已完成（见上表），提升状态需平台验收。

## 边界与已知限制

- `deployable=false`、`hardware_status=unverified`：平台整模型验收未做。
- backward kernel 不支持 attn_mask 是预存限制，本修复不触及。
- 只改前向 kernel 与 wrapper 一个文件；math/cudnn/flash 后端未修改。
- 真实 deepvk/USER2-base 权重未下载成功（镜像不稳定），e2e 用随机权重
  ModernBERT 同构复现，触发路径一致。
- 三个内核根因（A/B/D）相互独立但必须同时修复才能消除 problem20 的 NaN，
  故合为一个 fix；wrapper 修复（C）保护直接调用方。
- 评审修订（2026-12-04）：按评审意见把 bool 转换改为 0/-inf 并对低维 mask
  增加 expand（原来只 unsqueeze，B/H>1 越界）；新增
  `tests/review_broadcast_and_rowmask.py` 固化评审用例。
- 评审修订（第三轮，2026-12-05）：非因果分支有限 bias 指数尺度错位
  （根因 E，预存上游 bug，0/-inf mask 完全掩盖）改为自然尺度先加再统一
  乘 LOG2E；wrapper 前置拒绝不可广播维度；repro 增加用例 C。

## 安装

patch 针对 flag_gems 源码根 `src/flag_gems/ops/attention.py`
（v5.4.0 = commit `6ed2f39071ef85db26b7e64f0652a162f434959c`），`git apply`
干净，结果与 `src/flag_gems/ops/attention.py` 快照逐字节一致。安装、备份
和回滚使用管理仓库统一工具。

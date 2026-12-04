# Diagnosis

# 诊断：problem20（deepvk/USER2-base 特征全 NaN）的四个根因

## 症状与定位

`flag_gems.enable()` 后 ModernBERT 类模型（sliding_window + padding）特征
提取 mean-pooling 输出 921600/921600 全 NaN；关闭后正常。日志确认每层
attention 走 `_scaled_dot_product_efficient_attention` →
`flag_gems/ops/attention.py::scaled_dot_product_attention_forward`。

逐步缩小：随机权重 ModernBERT（4 层、sliding_window 128、batch (4,300) 右
padding）即可复现 → `F.scaled_dot_product_attention` 层面复现 → 定位到
`src/flag_gems/ops/attention.py`。

## 根因 A：全 -inf KV tile 产生不可自愈的 NaN

online-softmax 主循环 `_attn_fwd_inner` 里 `m_i` 初始化为 -inf。torch 生产
路径把 bool mask 转成 0/-inf 加性 bias（`convert_boolean_attn_mask`），当某
个 KV tile 的列**全部**被 mask（sliding window 的带外前缀、padding 尾部）
时：

```
qk = qk*scale + mask          # 整 tile = -inf
m_ij = maximum(m_i, max(qk))  # = -inf
qk = qk - m_ij                # -inf - (-inf) = NaN   ← 污染点
p = exp2(NaN) = NaN → l_ij、acc 全 NaN
alpha = exp2(m_i - m_ij)      # 无法清洗：后续 tile 的 alpha 与 NaN 无关，
                              # acc 中已写入的 NaN 保留到最后
```

关键实验：N=64、D=64，mask 仅列 54-63 可见（最后 tile）→ 全 NaN；仅列
0-9 可见（首个 tile 即有可见列）→ 数值正确。transformers 的 sliding window
+ padding bias 恰好让每个 query 行的开头若干 tile 全被 mask，因此
ModernBERT 层层产生 NaN 并在前向传播后扩散到全部特征。

**修法**：`m_shift = where(m_ij == -inf, 0, m_ij)`，`qk -= m_shift`、
`alpha = exp2(m_i - m_shift)`。全 mask tile 时 exp2(-inf-0)=0，p/l_ij/acc
不动，`m_i` 保持 -inf；直到出现有可见列的 tile，`m_ij` 变成有限值，此时
`alpha = exp2(-inf - m_ij) = 0` 一次性清零 `l_i/acc` 的历史权重并正确归一。
两个 STAGE 分支同样处理。

## 根因 B：V_block_ptr 复用 K 的 batch/head stride

`_attn_fwd` 中：

```python
kv_offset = batch_id*stride_k_batch + kv_head_id*stride_k_head
...
K_block_ptr = K + kv_offset + offs_n*stride_k_seqlen + ...
V_block_ptr = V + kv_offset + offs_n*stride_v_seqlen + ...   # ← 复用
```

K 和 V 的 batch/head stride 被假定相同。transformers ModernBERT 的 qkv 是
`Wqkv(hidden).view(B,L,3,H,D).unbind(dim=-3)` 出来的**非连续视图**
（strides (691200, 64, 2304, 1)），一旦其中一个被 `.contiguous()` 物化而另
一个保持原布局，两者 batch/head stride 不同，V 按错误的偏移读内存。

这个 bug 极难发现的原因：**batch 0 的偏移恰为 0**，无 padding 批次（偏移
模式相同）也正确。只有"混合布局 + batch>0"才出错。实测：k cont / v
strided maxdiff 1.466，k strided / v cont maxdiff 1.131，全 strided 或全
cont 正确。

**修法**：`k_offset` 与 `v_offset` 分别用各自的 stride 计算。

## 根因 C：wrapper 的 bool mask 语义反转与低维 mask

`F.scaled_dot_product_attention` 的 bool mask 语义是 **True=attend**。torch
生产路径 `convert_boolean_attn_mask` = `where(bool, 0, -inf)`。而 flag_gems
wrapper（直接调用 `_scaled_dot_product_efficient_attention` 时生效）写的是
`attn_mask.to(query.dtype) * -1.0e6`：True→1.0→乘 -1e6 变成被 mask，语义恰
好相反。另外 wrapper 直接取 `stride(3)`，2D/3D mask 会 IndexError（torch
composite 会先 expand 到 4D，所以只有直接调用 flag_gems op 的第三方代码
会踩到）。

评审（PR21）补充确认两处派生问题：

1. **只 unsqueeze 补维不够**。`(L,S)` mask unsqueeze 后是 `(1,1,L,S)`，
   batch/head stride 仍是 `L*S`；内核按实际 `batch_id/head_id` 乘 stride
   索引，B=2 或 H=3 时读越界内存。实测 B=2、H=3 共享 2D bool mask
   maxdiff 2.483、按 head 广播 3D mask maxdiff 0.980（batch 0 偏移为 0，
   侥幸正确——与根因 B 同样的掩盖效应）。
2. **有限值 -1.0e6 的整行遮蔽行为错误**。整行 False 时该行 bias 全为
   -1.0e6，softmax 退化为对 V 的均匀平均（Q=K=0、V=1 构造下输出 1.0），
   而 native bool 语义输出精确 0（PPU 实测一致）。fp16 下 -1e6 溢出为
   -inf 反而侥幸正确，fp32/bf16 错误。

**修法**：bool mask 按 torch `convert_boolean_attn_mask` 语义转
`where(bool, 0, -inf)` 加性 bias（与内核 m_shift/epilogue 守卫配合，整行
遮蔽行输出精确 0）；dim<4 的 mask 逐维 unsqueeze 后，把 size-1 的
batch/head/seq 维 `expand` 到真实网格范围，使广播维 stride 置 0；各维
既非 1 也不等于真实范围的输入在进入内核前以 ValueError 拒绝。

## 根因 E：非因果路径有限 bias 的指数尺度错位（评审第三轮发现）

非因果分支（STAGE 3，`is_causal=False` 的唯一路径）原代码：

```python
qk *= qk_scale * LOG2E     # QK 已转入 exp2 域
if HAS_ATTN_MASK:
    qk = qk + attn_mask    # ← bias 仍是自然尺度
```

softmax 应为 `exp(score*scale + bias)`，正确写法是 bias 与 QK 同尺度相加
后再转 exp2 域（因果 STAGE-2 分支正是这么写的：先
`qk = qk*qk_scale + attn_mask` 再 `*= LOG2E`）。0/-inf bias 完全掩盖这个
bug——exp2(-inf) 在两种尺度下都是 0、加 0 无操作——所以现有浮点用例
（0/-inf）全部侥幸通过。任何有限非零 bias（alibi、T5/相对位置 bias 类）
都会偏离 native。

评审构造：2 keys、Q=K=0、V=[0,1]、bias=[0,1]。native
softmax([0,1])·V = 0.731059；原公式 exp2 域中 [0,1] 归一化后得 0.666667。

**修法**：非因果分支改为 `qk *= qk_scale; if HAS_ATTN_MASK: qk += attn_mask; qk *= LOG2E`，与 STAGE-2 分支结构一致。STAGE-2 中的 -1.0e6 是因果
带外哨兵值（exp2(-1e6)=0 与尺度无关），不需要改动。

## 根因 D：全 mask query 行 epilogue 0/0

transformers 会把 pad query 行**整行** mask 成 -inf（query 侧也 mask）。
此时该行的 l_i 停留在 0，epilogue `m_i += log2(0)` 与 `acc / l_i[:, None]`
产生 NaN。native mem-efficient attention 对全 mask 行输出 **0 向量、LSE
-inf**。

**修法**：epilogue 加 `l_i = where(l_i == 0, 1, l_i)`。对被 mask 行 m_i 保持
-inf，存储的 LSE 不变（-inf），零累加器除以 1 仍是 0，与 native 对齐；对
正常行无影响。

## 为什么 problem20 需要 A+B+D 同时修复

- A 修掉后，transformers 实际输入（非连续 qkv 视图）仍触发 B → 有效行错值；
- B 修掉后，pad query 行仍因 D 产生 NaN → NaN 沿残差流扩散；
- D 修掉后才有：特征 NaN 0/3072、on/off maxdiff 5.96e-07。

C 独立于 problem20 的生产路径（torch 已在 C++ 侧转换 bool mask），但保护
直接调用 flag_gems wrapper 的调用方（第三方嵌入、remote code 模型）。
E 是评审第三轮发现的预存上游 bug，与 problem20 的 0/-inf mask 无关，但
影响所有有限 bias（alibi/T5 类）的非因果注意力，一并修复。

## 排查中排除的方向（防走回头路）

- `torch.where` / `masked_fill` / `logical_not` 在 flag_gems 下的转换均正确
  （逐 overload 单测过）；早期"bool 用例仍 NaN"是测试脚本自身把 bool mask
  直接加进参考计算的构建错误（全 False mask → 全 mask 行）。
- spy 看到的"到达内核的 float mask 全 -inf"同样来自全 False 构建错误，而非
  pad/expand 链路损坏。
- flag_gems code_cache（~/.flaggems/code_cache）按 kernel 源码哈希缓存，
  改动后新进程正确重编译，不是干扰源。

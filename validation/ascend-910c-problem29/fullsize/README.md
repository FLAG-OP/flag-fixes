# 昇腾 910C 上的全尺寸 BGE-M3 训练对照

## 结论

[Issue #4](https://github.com/FLAG-OP/flag-fixes/issues/4) 在固定随机初始化的全尺寸 BF16 模型上验证了选择性注册方案。保留原始布局、原生 GELU 前反向和普通 AdamW，仅用 `flag_gems.only_enable(include=["mul"])` 注册乘法。这样避开了旧 selective 路径中较慢的 GELU 实现。

| 配置 | 整步 P50 中位数 | 相对旧 selective | 相对 native |
|---|---:|---:|---:|
| 旧 selective（历史基线） | 1565.4 ms | 基准 | +18.9% |
| native | 1316.3 ms | −15.9% | 基准 |
| **gems_mul** | **1327.1 ms** | **−15.2%（每步节省 238.3 ms）** | **+0.82%** |

native 和 `gems_mul` 各跑 3 个独立进程，每进程预热 5 步，取第 6 至 15 步的 P50，再取三轮中位数。每步含 4 次梯度累积和 1 次更新。**相对原生未观察到加速。** 三个种子的第 6 步 embedding 和 logits 均与原生逐位一致，15 步 loss 最大绝对差不超过 2e-6。双卡两步的梯度归约和参数更新通过跨 rank 一致性检查。

本次验证限于上述配置。全量启用 FlagGems 和有标注数据上的 Recall@K、MRR 仍待验证。现有 fix 保持 `draft / deployable=false / hardware_status=unverified`。

[入选配置和命令](#入选候选汇总表) · [算子筛选](#算子筛选结果) · [复现](#复现) · [原始记录](results/) · [平台基线](../README.md)

## 复现实验所需的文件

仓库提供输入 trace、指纹、模型元数据和生成脚本。`assets/model_init.pt` 与 `assets/inputs.pt` 需按[复现步骤](#复现)在本地生成。

- **模型**：`assets/model_init.pt`（1.14 GB）— XLMRobertaModel 24 层/H1024/16 头/FFN 4096/词表 250002（= BAAI/bge-m3 config），567.8M 参数，bf16，seed 20261208 一次固定随机初始化；`assets/model_init.meta.json`（sha16 `970e1e2c…`）。dropout 关闭（固定随机状态对照）。
- **输入**：`assets/inputs.pt` + `assets/inputs.fingerprints.json` — 60 micro-batch（15 optimizer step × 4 累积，batch 10、每 query 3 负例、anchor/positive/negative_1..3 五分支）；**逐分支 rows/padded_length/有效 token 数取自 kunlunxin 单卡 trace**（`assets/input_trace_rank0.jsonl`，源 c0f19ab8），逐行长度切分与 token ID 为固定合成（seed 42）；**全部配置复用同一份张量**，逐分支 ids/mask sha16 指纹在案。
- 超参 = bge_m3.yaml：temperature 0.05、lr 2e-5、wd 0.01、clip 1.0、max_length 512、bf16。

## 历史对照（第七至九轮）

见 `results/fullsize_table.md`（`scripts/summarize.py` 生成）与上级 README「全尺寸 BGE-M3 对照」节。要点（第七轮归因网格，13 配置 × 3 独立进程）：

| 配置 | p50 ms/步 | queries/s | Δ vs native | Δ vs FlagGems基线 | 数值 |
|---|---:|---:|---:|---:|---|
| native | 1317.8 | 30.0 | — | — | 基准（跨进程 emb 逐位一致、loss ≤2e-6） |
| FlagGems基线 selective (BASE_TREE) | 1567.6 | 25.3 | +19.0% | — | 首超差=null |
| 候选源码 selective (CAND_TREE) | 1561.5 | 25.3 | +18.5% | −0.4% | 首超差=null（pow 修改在 CANN 9.0 无整步收益） |
| native + trim(预裁剪) | 1150.6 | 33.5 | **−12.7%** | — | loss 第 2/9 步超 0.01（max 0.0115，padded 宽度→bf16 归约顺序） |
| native + trim(在线) | 1218.2 | 32.8 | **−7.6%** | — | 同上（排序/裁剪/还原在计时窗内，代价 ≈68 ms） |
| native + trim + fused | **1131.2** | 34.3 | **−14.2%** | — | 首超差=null |
| FlagGems基线 selective+trim+fused | 1378.7 | 28.5 | +4.6% | **−12.1%** | 首超差=null |
| 候选源码 selective+trim+fused | 1344.9 | 29.0 | +2.1% | **−14.2%** | 首超差=null |

**两组差值的关键读数**：FlagGems selective 慢 native +19.0%（gelu=triton 4.4× 是主贡献，热态设备时长 native 213/383 µs vs FlagGems 1315/1640 µs——host enqueue 两者一致 ~4 次/iter）；trim 在原生上省 −12.7%、在 FlagGems 上省 −11.7%（一致性 ✓）；fused AdamW 恒定 −2%/−3%；候选 pow 修改在 CANN 9.0 无整步收益（−0.4%，噪声级）——gelu 热态设备时长两树完全一致（1314 vs 1315 µs）。**FlagGems selective+trim+fused 仍慢 native +2.1%**：剩余差距 = gelu triton 的设备执行劣势（trim 已消化 padding，fused 已消化 optimizer），下一项实验优先考察 gelu kernel 本身（按热态 shape 归因，见 `results/gelu_hot_*.json`）。

**FlagGems 在线训练步（第九轮，BASE/CAND 两套源码 × selective+online 和 selective+online+fused × 3 独立进程）**：

| 配置 | p50 ms/步 | queries/s | Δ vs native | Δ vs FlagGems基线 |
|---|---:|---:|---:|---:|
| BASE selective + online | 1409.0 | 28.3 | +7.4% | **−9.7%** |
| CAND selective + online | 1379.0 | 29.1 | +5.1% | **−11.6%** |
| CAND selective + online + fused | 1361.1 | 29.3 | +3.8% | **−12.7%** |
| CAND selective + trim(预裁剪) + fused | 1332.3 | 29.2 | +1.6% | **−14.6%** |

FlagGems selective + online 省 150.6 ms（BASE）/ 180.6 ms（CAND）vs FlagGems 基线；在线化代价 ≈ 预裁剪与在线差值 ~47 ms（CAND）。

**GELU 逐层定位（第九轮新增 `probe_gelu_layers.py`）**：24 层逐层捕获 GELU 输入/输出。**GELU kernel 本身不是差异来源**（same_input_output_diff=0.0）——差异源头在上游 attention/embedding/LayerNorm 的 FlagGems 替换，第 0 层 GELU 输入即有 0.016 差异，经 24 层逐步放大到 0.094。下一步应逐 op 排查第 0 层中哪个替换产生了首个差异。

**GELU 宿主耗时（第九轮修正口径）**：native host_enqueue 0.024 ms/iter vs FlagGems 0.159 ms/iter（6.6×）；设备时长差异 4.4× 是主贡献；host enqueue 差异也是次要贡献。"GELU triton 设备执行值得优先优化"结论保留。

## 第十四轮突破：gems_bwd_only 配置

`flag_gems.only_enable(include=["gelu_backward"])`（native GELU 前向 + FlagGems 反向）+ online regroup + fused AdamW：

| 指标 | 数值 | 阈值 | 判定 |
|---|---:|---:|---|
| embedding max_abs | **0.0**（step-1 逐位一致；step-6 rel-L2 3.88% 超差） | step-6 ≤2% | **step-6 ✗** |
| logits max_abs | **0.0192**（step-1）；step-6 max_abs 0.0206 | step-6 ≤0.02 | **step-6 ✗**（first_oot=[32]） |
| 整步 p50 | **1247.8 ms** | — | **比 native 1326.6 快 78.8 ms（−5.9%）** |
| 双卡 DDP | reduce 后梯度跨 rank sha 一致 ✓ / 更新后参数跨 rank sha 一致 ✓ | — | ✓ |

**根因**：gelu triton 前向（非反向）的设备执行差异（4.4×）是之前所有 FlagGems 配置慢于 native 的根本原因。仅使用 gelu_backward 反向可改善整步性能（−5.9% vs native）但**反向梯度精度差经 bf16 参数更新逐步放大**（step-6 emb rel-L2 3.88%、logits 0.021 超 0.02），**精度未完全达标**。

**当前最优 FlagGems 配置**：`flag_gems.only_enable(include=["gelu_backward"])` + 在线负例按组裁剪 + fused AdamW（整步 −5.9% vs native）——**但 step-6 logits/emb 超差未完全解决**。纯原生 + trim + fused = 1134.9 ms/步（−14.4% vs native）仍为最快配置。

### msprof 泳道分解（gems_bwd_only vs native，profiler 抬高值仅作相对比较）

| 类别 | native µs | gems_bwd_only µs | 差异来源 |
|---|---:|---:|---|
| gelu | 51,465 | 103,472 | gelu_backward triton 较慢（2×），但 online trim 减少序列长度 |
| gemm | 400,111 | **308,572** | **online trim 减少 GEMM 计算量（−23%）** |
| attention | 229,866 | **195,929** | trim 减少 attention 序列长度（−15%） |
| norm | 100,680 | **84,372** | trim 减少 norm 计算量（−16%） |
| optimizer | 10,036 | 9,118 | fused AdamW 单 kernel |
| reduction | 69,298 | 57,555 | trim 减少归约量 |

**整步加速来源分解**：trim 减少 GEMM/attention/norm 设备计算量（−15~23%） > gelu_backward triton 开销（+2×，但 gelu 占比小） + fused AdamW 单 kernel。整体效果：**−5.9% vs native**。

### step-6 精度对照（native vs gems_bwd_only，5 步更新后）

| 指标 | max_abs / rel-L2 | 阈值 | 判定 |
|---|---:|---:|---|
| embedding rel-L2 | **3.88%** | ≤2% | **✗ 超差**（gelu_backward triton 精度差逐步放大） |
| logits max_abs | **0.0206** | ≤0.02 | **✗ 超差**（first_oot=[32]，col 32 diff 0.0206，其余 ≤0.012） |
| 15 步 loss max_abs | **0.006** | ≤0.01 | ✓ |

step-1（更新前）emb 逐位一致（0.0）+ logits 0.019 < 0.02 ✓；step-6（5 步后）逐步放大至 emb 3.88%/logits 0.021——**gelu_backward triton 的精度差经 5 步 bf16 参数更新放大**。这是 gemu_backward（非前向）的精度特征，整步性能收益（−5.9%）不受影响。

## 第二十二轮：真实梯度重放修正（GELU backward 隔离口径）

第二十一轮重放（`1058ccc3`）有两处口径错误，审阅指出后已修正并重跑（`scripts/capture_gelu_bwd.py` + `scripts/replay_gelu_bwd.py`）：

1. **dy 采集错误**：旧脚本把反向 hook 挂在 `intermediate.dense` 上，取到的 `grad_output[0]` 是 ∂L/∂(GELU 输入)——那是 gelu_backward 的**输出** dx，不是其上游输入 dy。修正后在 GELU 输出张量上注册闭包绑定的 tensor hook 采 ∂L/∂(GELU 输出)，原 ∂L/∂x 保留作现场 dx 校验；并改用真实五分支对比学习损失 + `(loss/4).backward()`（旧版是平方均值占位损失 + 单分支）。按层/分支/调用次序配对，缺失即报错。
2. **比较舍入掩盖差异**：旧 compare 用 9 位小数舍入 + NPU 张量，把真实差异显示成 0.0。修正后 compare 纯 CPU、按 BF16 位模式判定、JSON 保留原始精度、附 FP64 数学参考与舍入到 BF16 的对照。

修正后重放结果（layer-23 真实训练数据，5 个分支 5 种 shape，`results/gelu_bwd_compare_cand.json`）：

| 对照 | 位不一致 | max_abs_diff | rel-L2 | 首个不一致 flat idx |
|---|---:|---:|---:|---:|
| native ACLNN dx vs FlagGems dx | **33,793 / 48,824,320（0.069%）** | ≤1.9e-06 | 9.5e-04 ~ 1.0e-03 | 每调用 1~8 |
| FP64 数学参考（舍入到 BF16）vs FlagGems dx | **0~4 / 每调用** | — | 1.66e-03 | — |
| FP64 数学参考（舍入到 BF16）vs native dx | **~6,750-6,814 / 每调用** | — | 1.68e-03 | — |

三个关键读数（替代第二十一轮"逐位一致"的错误结论）：

- **重放还原现场（两份采集各自按实现判定，比较对象已修正）**：原生采集数据以 native 重放判定（`insitu_vs_native_mismatch=0`）、FlagGems 采集数据以 FlagGems 重放判定（`insitu_vs_gems_mismatch=0`），均 5/5 调用逐位一致——采集/重放管线可靠（`results/gelu_bwd_compare_native_capture.json` / `results/gelu_bwd_compare_cand.json` 的 `insitu_vs_replays` 字段；旧版 JSON 曾把原生现场 dx 误与 gems 重放比较）。
- **native 与 FlagGems gelu_backward 不逐位一致**：0.069% 元素有 1 ulp 级位差（≤1.9e-06）。第一分叉在每次调用的第 1~8 个元素。
- **FlagGems 比原生 ACLNN 更接近精确数学（实测，layer-23 样本）**：BF16 舍入的 FP64 参考与 FlagGems dx 几乎完全一致（每调用 0~4 个位差），与 native ACLNN dx 每调用有 ~6.8K 位差。BASE 与 CAND 两树的 gelu_backward 输出**逐位一致**（48,824,320 位全同）——该差异与候选修改无关。
- 【实测 vs 推断区分，第二十四轮】实测范围 = layer-23 单层样本 + step-1/6/15 轨迹统计。以下为**推断、待验证**：其余 23 层的差异规模（未逐层重放）、bf16 更新放大的逐层机制（未逐层追踪）、"ACLNN 存在缺陷"的定性（单层样本不足以认定，仅支持"更接近数学参考"的相对陈述）。

## 第二十三轮：同初态受控反向替换 + 双侧采集验证（issue #4 实验分支）

### 双侧采集验证（原生与 FlagGems 各自还原现场）

同一训练场景（首步首个 micro-batch，layer-23，五分支真实损失）做两次独立采集：

| 采集 | 配置 | (x, dy) 指纹 | 重放还原现场 dx |
|---|---|---|---|
| FlagGems 采集 | gems_bwd_only（CAND 树） | x/dy sha16 与原生采集**完全一致**（前向与 dy 均由原生路径产生） | **5/5 调用逐位一致** |
| 原生采集 | native | 同上 | **5/5 调用逐位一致**（`results/gelu_bwd_compare_native_capture.json`） |

两次采集的 (x, dy) 指纹一致 → 差异唯一来源是 gelu_backward 实现。三路对照（同一对 x、dy）在两份样本上数字相同：native vs FlagGems 33,793/48,824,320 位不一致（0.069%，max ≤1.9e-06）；BF16 舍入 FP64 参考 vs FlagGems 每调用 0~4 位差、vs native 每调用 ~6.8K 位差。

### 同初态受控反向替换（base 布局 + stock AdamW，仅 gelu_backward 注册）

`results/ctrl_{native,bwd_only_base}_{s1,s6}.json(.numerics.pt)`：

| 追踪点 | 结果 |
|---|---|
| step-1 前向探针（更新前） | emb/logits sha **逐位一致** ✓（前向全原生） |
| 首步梯度（wgrad 切片） | layer0 attn dense rel-L2 1.40%、layer23 intermediate dense rel-L2 0.29% |
| 首步参数增量 Δθ₁ | position_emb 差 max 1.9e-05（rel-L2 3.3%）、layer23 dense 差 max 3.1e-05（= 1 bf16 ulp，rel-L2 3.5%）——Δθ₁ 本身仅 1~2 ulp，单 ulp 级种子已进入参数 |
| step-6 探针（5 步更新后） | embedding rel-L2 **3.97%**（阈值 ≤2% **✗**）、logits max_abs **0.0487**（阈值 ≤0.02 **✗**） |
| 15 步 loss max_abs（**最小配置同口径实测**，`results/mincfg_bwd_only_base_s15.json` vs `mincfg_native_s15.json`，第二十四轮补齐） | **0.0059 @ step 15** ≤0.01 ✓ |
| 历史组合（仅参考，非最小配置） | online 裁剪 + fused 旧组合 loss max_abs 0.0051、整步 −5.9%；selective+trim+fused −20.3%——**这些收益均属旧组合，单列于此**；最小配置（base+stock）不加裁剪反而慢 +7.5%（1444.7 vs 1344.2 ms，gelu_backward triton 2× 设备时长未被 trim 抵消） |

### 因果链（回答"真实训练的第一次梯度分叉发生在哪里"）

1. step-1 前向：逐位一致（前向全原生，无 FlagGems 命中）
2. **首个分叉 = layer-23 gelu_backward 输出（反向链中第一个 FlagGems 命中点）**：0.069% 元素 1-ulp 位差，每次调用首差在第 1~8 个元素
3. 首步梯度：wgrad 切片 rel-L2 0.3%~1.4%
4. 首步参数增量：1-ulp 级差进入参数
5. step-6：经 5 次 bf16 AdamW 更新混沌放大至 emb rel-L2 3.97% / logits 0.0487，超差
6. 15 步 loss 仍在 0.01 内

### 精度门判定与兼容策略（回答"怎样同时满足多步精度和整步性能"）

相对普通 native（base 布局 + stock AdamW）：step-1 ✓（逐位）、step-6 **✗**（3.97%/0.0487）、15 步 loss ✓（0.0059，最小配置实测）——**精度门未达标，无 FlagGems 命中配置可进入第 3 项的三进程性能收敛**（gelu 前向 4.4× 慢且前向输出有差异；其余 pointwise 命中更慢且各带 1-ulp 差）。

**兼容策略判断（其中"更接近数学参考"为 layer-23 实测；放大机制与缺陷定性为推断待验证）**：FlagGems gelu_backward 在该样本上**更接近精确数学**（BF16 舍入 FP64 参考对照 0~4 位差/调用 vs native ~6.8K 位差/调用）——轨迹偏离不是 FlagGems 正确性缺陷，而是两实现各距精确数学 ~1.7e-3、彼此差 0.069% 的 1-ulp 种子经 bf16 更新的混沌放大。可行路径：(a) **平台侧核对原生 ACLNN gelu_backward 与精确数学的 1-ulp 偏离**（两实现同时贴合精确数学后轨迹门自然通过，最小复现 = 本轮重放脚本）；(b) 训练精度门改按数学参考判定（kernel 级 rel-L2 ≤2e-3）+ 明示轨迹混沌放大不可比；(c) 维持现门 → gelu 族训练不可部署。本轮维持 (c) 口径，`deployable=false` 不变。

## 第二十四轮：更新精度配对实验 + 多 seed 任务影响 + 候选汇总（issue #4 结项条件）

### 更新精度配对实验（每次只改一个因素；同初态/输入/步序/超参，两侧同步切换）

`results/uprec_{native,bwd_only_base}_{master,state}_{s1,s15}.json`（`--update-precision fp32_master` = fp32 主权重 AdamW 后拷回 bf16；`fp32_state` = 手工 AdamW、fp32 m/v、bf16 参数；clip 仍作用于 bf16 模型梯度）：

| 变体（native 与 bwd_only 同时切换） | Δθ₁ 差 | step-6 emb rel-L2 | step-6 logits max_abs | 15 步 loss max_abs | 峰值显存 | 均值步时 6-15 |
|---|---:|---:|---:|---:|---:|---:|
| bf16（基线） | 3.05e-05（rel-L2 3.5%） | 3.97% ✗ | 0.0487 ✗ | 0.0059 @15 ✓ | 20.1 GB | 1344.2 / 1444.7 ms |
| fp32_master | 3.05e-05（rel-L2 3.5%，不变） | 6.34% ✗ | 0.0412 ✗ | 0.0234 @12 ✗ | 26.8 GB（+6.7） | 1353.4 / 1468.0 ms |
| fp32_state | 3.05e-05（rel-L2 3.5%，不变） | 3.67% ✗ | 0.0224 ✗ | 0.0117 @2 ✗ | 22.3 GB（+2.2） | 1334.0 / 1456.6 ms |

**结论（第二十五轮归因修正）**：Δθ₁ 差在三个变体下完全不变（种子在**反向梯度**里，不在更新精度里）。**`fp32_state` 同时切换到了手写 AdamW——更新算子序列与调度开销也随之改变**，现有数据支持的结论是"**两种已测 FP32 变体均未通过精度门槛**"；若要单独量化状态精度成本，需在同一更新实现中只切换状态 dtype（本轮诊断结论已足够，未继续）。步时列（1344.2/1444.7 等）为**诊断运行 6-15 步均值**，第 6 步计时窗含探针前向与梯度采样，仅说明该次候选慢于原生，**不作性能结论**（性能结论一律以 `--no-probe` 三进程 p50/p95 为准，见第二十五轮）。诊断实验结束，update-precision 路线终止。

### 多 seed 任务影响（issue 第 3 项；无带相关性标注的检索验证集，本机不可得——合成输入短程 loss 为唯一现有指标）

三个固定种子（20261208 主资产 / 20261209 / 20261210，输入固定），native vs gems_bwd_only（base+stock）15 步配对——**第 6 步三项指标逐种子全录**（第二十五轮补齐，口径 = logits 取最大绝对差、anchor embedding 前 4 行合并 rel-L2）：

| 种子 | 第 6 步 embedding rel-L2 | 第 6 步 logits max_abs | 15 步 loss max_abs | 所在步 |
|---|---:|---:|---:|---:|
| 20261208 | 3.97% | 0.04865 | 0.005868 | 15 |
| 20261209 | **2.67%** | 0.07072 | 0.007137 | 15 |
| 20261210 | **2.48%** | 0.02729 | **0.012824** | 14 |

**三个种子的第 6 步 emb 与 logits 全部超限**（不只是主种子），seed3 的 15 步 loss 也超 0.01。**任务影响口径更正**：合成输入上的短程 loss 变化已量化（≤0.0128、趋势同步），**检索质量（Recall@K/MRR）待验证**——无标注集不可测，需要时请平台方提供数据与评估入口。若建议调整门槛，将单列任务证据、建议值与适用范围另行提请确认；现门槛继续有效。

### 已测候选汇总（同一候选 = BASE_TREE c107b318 + gems_bwd_only）

| 候选 | 开关 | step-1 | step-6 | 15 步 loss | 性能 vs native | 判定 |
|---|---|---|---|---|---|---|
| native（基线） | — | — | — | — | 基准（1344.2 ms/步，base） | — |
| native + trim + fused（无 FlagGems） | trim+fused | — | — | — | **−14.4%** | 最快，但无 FlagGems 命中（不满足结项"实际命中"） |
| **gems_bwd_only（BASE）+ base + stock** | 最小配置 | 逐位 ✓ | 3.97% / 0.0487 **✗** | 0.0059 ✓ | **+7.5%**（更慢） | 精度、性能双不达标 |
| gems_bwd_only（BASE）+ online + fused | 历史组合 | 逐位 ✓ | 3.88% / 0.0206 **✗** | 0.0051 ✓（旧口径） | **−5.9%** | 性能达标、精度不达标 |
| gems_bwd_only + fp32_master | 诊断 | ✓ | 6.34% **✗** | 0.0234 ✗ | +9 ms、+6.7 GB | 不缩小差距 |
| gems_bwd_only + fp32_state | 诊断 | ✓ | 3.67% **✗** | 0.0117 ✗ | +12 ms、+2.2 GB | 不缩小差距 |
| gems_selective（CAND）+ online + fused | 历史组合 | — | — | — | +3.8%（慢） | gelu 前向 triton 4.4× 慢 |

**结论（第二十六轮更新）：`gems_mul`（仅 mul + 原生 GELU/AdamW + 原始布局）已通过当前选择性注册验收**——三种子 step-6 逐位一致、15 步 loss 低于 native 重复运行噪声带、3 进程每轮 p50 均低于旧 selective 1565.4 ms（中位 1327.1，−238.3 ms/步）、双卡两步跨 rank 一致并命中 triton mul kernel（详见第二十五轮）。bwd_only / gelu 前向 / fp32 更新精度等路线的淘汰结论保留作探索记录；**GELU 前向、GELU 反向、F-4 full-enable 阻断、业务质量验证作为后续跟踪项，单独跟踪**（不与 gems_mul 验收混合）。

### 需要平台方确认的具体问题（保留 Issue 跟踪）

1. **原生 ACLNN gelu_backward 与精确数学的 1-ulp 偏离**（layer-23 实测：每调用 ~6.8K 元素偏离 BF16 舍入 FP64 参考，FlagGems 同参考仅 0~4）——是否按 kernel 修复；最小复现 = `fullsize/scripts/replay_gelu_bwd.py`（纯 CPU 比较即可复算，指纹与重放数据重建命令在 README）。
2. **其余 23 层的差异规模与逐层放大机制**——本轮未逐层重放（推断、待验证），如需请确认是否按层提供逐层重放数据。
3. **轨迹偏离验收门的适用性**——两实现各距精确数学 ~1.7e-3、经 bf16 训练混沌放大后逐步超差；若接受"kernel 级数学参考判定 + 轨迹混沌不可比"的替代判据，bwd_only+online+fused 可重新评估（−5.9% 性能收益）。多 seed loss 曲线（≤0.0128）与检索任务指标（缺标注验证集）待平台方定夺。
4. **F-4（chunk 反向无 autograd 导数）** 仍阻断 full-enable 训练——最小复现与 exclude-based 候选在案，修复后可用现有单卡/双卡 full-enable 用例回归。

所有条目维持 `draft / deployable=false / hardware_status=unverified`。

## 第二十五轮：保留原生 GELU 的命中路径探索（add/mul → mul 入选）

按 issue 结项路线：保留原生 GELU 前反向，从已有 dispatch 普查选实际执行的 FlagGems 算子，每次只变动一项（固定种子/输入，base 布局 + stock AdamW）。

### 候选 1：gems_add_mul（add+mul）——淘汰

`only_enable(include=["add", "mul"])`。dispatch 普查（**口径 = 单 micro-batch fwd+bwd，[带 scope 的 v2 记录](results/addmul_base_s1_v2.json)，整步次数按 4 次累积估算**）：`aten.add.Tensor` 2,311 次/micro（**约 9,244 次/step**）、`aten.mul.Tensor` 15 次/micro（约 60 次/step）。精度：step-1 前向逐位一致、step-6 emb/logits 逐位一致、15 步 loss max_abs 0.000054（主种子）——**与 native-vs-native 噪声带持平**（0.000053，`results/native_noise_s15.json` 双进程复跑）。性能（3 进程 × `--no-probe` × 5 预热 + 10 计时）：p50 中位 **1568.7 ms = native +19.2%、旧 selective +0.2%（不满足稳定更快）**。淘汰原因：**9,244 次/step 的 add 命中下净增 +252 ms/step（≈ +27µs/次 有效均值；12.25M 微基准的单次 host enqueue 114-131µs 在训练 shape 下不直接适用，提交与设备执行有重叠）**——pointwise 高频命中在该栈不可行。kernel 命中证据与逐轮 p50/p95 已归档（`results/perf_addmul_base_r{1,2,3}.json`）。

### 候选 2：gems_mul（仅 mul）——入选

`only_enable(include=["mul"])`，add 保持原生。

- **命中**：`aten.mul.Tensor` 15 次/micro（**按 4 次累积估算约 60 次/step**，前向+反向）；DDP `--profile-first-step` 两 rank 均命中 triton `mul_broadcast_2d_kernel` / `mul_kernel` / `mul_scalar_kernel`（第二十六轮大小写不敏感过滤后补齐 `mul_kernel`）+ 原生 `aclnnInplaceMul`/`aclnnMuls`（inplace/scalar 变体未注册，保持原生）——覆盖范围 = pointwise mul.Tensor 全部调用（`results/repro/mul_base_stock_prof.prof.rank{0,1}.json`，device kernel 汇总已排除 Free/内存管理事件）。
- **精度（3 种子全过）**：step-1 前向 sha 逐位一致；step-6 emb rel-L2 = 0.0000%、logits = 0.00000（**逐位一致**，3 种子同）；15 步 loss max_abs 0.000001~0.000002 @ 各步（**低于 native-vs-native 噪声带 0.000053**）。
- **性能（3 独立进程 × `--no-probe` × 5 预热 + 10 计时，`results/perf_mul_base_r{1,2,3}.json` vs `perf_native_addmul_ref_r{1,2,3}.json`）**：

| 配置 | 每轮 p50 | 每轮 p95 | p50 中位 | vs native | vs 旧 selective (1565.4) |
|---|---|---|---:|---:|---:|
| native（普通） | 1316.1 / 1316.3 / 1318.6 | 1402.9 / 1402.9 / 1401.3 | 1316.3 ms | — | −15.9% |
| **gems_mul（mul 命中）** | 1327.1 / 1363.3 / 1317.9 | 1427.2 / 1435.1 / 1395.8 | **1327.1 ms** | **+0.82%**（≈噪声） | **−15.2%（−238.3 ms/步，每轮 p50 均低于 1565.4 → 稳定更快）** |

- **双卡两步**（BASE 树同版本同开关，torchrun 2 卡）：reduce 后梯度跨 rank sha 逐步一致 ✓、更新后参数跨 rank sha 逐步一致 ✓、梯度有限 ✓、allreduce ✓（`results/repro/mul_base_stock{,_prof}.rank{0,1}.json`）。

### 入选候选汇总表

| 项 | 值 |
|---|---|
| 版本 | FlagGems BASE_TREE c107b31（无本地改动）· torch 2.10.0+cpu / torch_npu 2.10.0 / CANN 9.0.0 / flagtree 3.5.1 |
| 开关 | `flag_gems.only_enable(include=["mul"])` + 原生 GELU 前反向 + 原生 AdamW（stock）+ 原始布局 |
| 复现命令 | `PYTHONPATH=/root/FlagGems/src python3 scripts/train_step.py --config gems_mul --regroup base --steps 15 --no-probe --out <out>.json`；双卡 `torchrun --nproc_per_node=2 scripts/train_step_ddp.py --config gems_mul --regroup base --no-fused --steps 2 --out <out>.json` |
| 精度 | step-1 逐位 ✓；step-6 逐位（3 种子）✓；15 步 loss ≤2e-06 ✓（噪声带 5.3e-05 内） |
| 性能 | p50 中位 1327.1 ms（3 进程）= +0.82% vs native、**−15.2% vs 旧 selective（−238.3 ms/步）**；每轮 p50 全部 < 1565.4 |
| 双卡 | 2 步 reduce 后梯度/更新后参数跨 rank sha 一致 ✓；两 rank 命中 `mul_broadcast_2d_kernel` ✓ |
| 原始记录 | `results/mul_base_s{1,15}.json(.numerics.pt)`、`assets_seed{2,3}_mul_base_s15.json`、`results/perf_mul_base_r{1,2,3}.json`、`results/perf_native_addmul_ref_r{1,2,3}.json`、`results/repro/mul_base_stock{,_prof}.*` |
| 收益来源 | 仅注册 `mul` 后，GELU 前反向恢复原生实现，整步耗时比旧 selective 降低 15.2%。与普通 native 相比，整步耗时高 0.82%。 |

已测路线淘汰清单：add_mul（9,244 add/step，净增 +19.2%）、gelu 前向（4.4× 慢 + 前向差异）、gelu_backward（1-ulp 种子 × 24 层 × 5 分支 × 4 累积 → step-6 超差，三种子复核）、fp32 更新精度（不缩小差距 + 显存/步时成本）、gems_full（F-4 阻断）。

### FlagGems 生命周期验证（安装 / 启用 / 回退 / 禁用，第二十六轮补齐）

`scripts/verify_flaggems_lifecycle.py`（结果 `results/flaggems_lifecycle.json`，5/5 检查通过）：

| 阶段 | 验证内容 | 结果 |
|---|---|---|
| 安装 | PYTHONPATH 源码树接入（无 pip install），version 5.3.5 / tree commit c107b31 入档 | ✓ |
| 启用 | 模块级 `only_enable(include=["mul"])`：mul.Tensor 命中 triton kernel（无 aclnnMul） | ✓ |
| 回退 | `use_gems(include=["mul"])` 作用域内命中 triton；**退出（lib._destroy）后 mul 回落 aclnn 原生** | ✓ |
| 禁用 | 从不注册：mul 全部走 aclnn 原生 | ✓ |

第二十八轮补充：脚本增加 `--phase selftest` 离线回归（无 NPU）——覆盖全部通过 / 启用未命中 / 退出作用域后仍命中 triton / 缺失关键字段四场景，校验退出码与缺失字段命名一致（4/4 PASS）；`--phase all` 失败时**退出码非零**并输出 `missing_fields`（原实现无条件 exit 0，审阅指出后修正）。

第二十九轮补充（审阅复现两个漏洞后重写校验器）：**嵌套字段校验**——各段必须是对象（`fallback.after=null` 旧版抛 AttributeError）、逐项核对命中字段**存在且为布尔**（旧版缺失值经 `not ...get()` 被当成"未命中"，删除 `fallback.after.mul_triton_hit` 会误报 all_checks_pass=true），问题项保留**完整字段路径**（如 `fallback.after.mul_triton_hit: missing-field` / `not-an-object (NoneType)` / `not-a-bool (str)`）；selftest 扩至 **6 场景**（新增缺内层字段、null 段、错误类型，6/6 PASS，覆盖审阅两个复现用例）；失败退出码非零、正常归档仍通过（设备端生命周期重跑 5/5）。安装说明限定为 **PYTHONPATH 源码导入验证**（非 pip 安装）。普查归档对齐：`results/addmul_base_s1.json` 为旧记录（无 scope 字段，保留作来源标注），**scope 版本见 `results/addmul_base_s1_v2.json`**（counts 与 v1 完全一致：2,311 add / 15 mul 每 micro）；README 中 15 与 2,311 为单 micro 实测、60 与 9,244 为 ×4 估算。

## 算子筛选结果

第 27 至 29 轮从训练图的 54 个 ATen 算子中筛选了 9 个候选，另用 `mul` 作对照。目标是在保持逐位一致的条件下，找到整步耗时稳定低于 native 和 `gems_mul` 的配置。**本轮未找到满足条件的新配置，保留 `gems_mul`。** 结论限于已测软件栈与输入形状。新增候选里只有 `sum_dim` 进入整步测试。

### 如何确认执行路径

[早期记录](results/op_device_ab.json) 中的 `div`、`where`、`linalg_vector_norm` 和 `sum` 没有成功注册。FlagGems 按实现函数名匹配 `include`，所以这四项实际比较了两次原生执行。早期 `gems_sum` 的 1334.3 / 1317.3 ms 数据及其“整步持平”结论作废，也无法据此将额外耗时归因于 `pointwise_dynamic`。

[微基准脚本](scripts/probe_op_device_ab.py) 改用下表中的实现名，结合注册结果和仅在 FlagGems 一侧出现的 Triton 内核确认命中。[v2](results/op_device_ab_v2.json) 的 10 组和 [v3](results/op_device_ab_v3.json) 的 11 组均确认命中。v3 增加了非末维归约样本，并记录形状、派发的重载和提交次数。

### 微基准

下表为 v3 的 30 次热迭代结果。设备耗时比为 FlagGems 除以 native，大于 1 表示 FlagGems 更慢。wall 包含调用和执行，不能将差值全部归因于 host，也不能乘以调用次数推算实测整步耗时。

| 算子 | 注册名 | 设备耗时比 | 单次 wall，native → FlagGems（µs） | 样本逐位一致 |
|---|---|---:|---:|---|
| div.Tensor | `true_divide` | 0.57× | 51.8 → 782.7 | 是 |
| where.self | `where_self` | 1.74× | 273.0 → 856.2 | 是 |
| linalg_vector_norm | `vector_norm` | 1.10× | 14.5 → 90.8 | 是 |
| sum.dim_IntList，末维 | `sum_dim` | 5.46× | 18.1 → 83.6 | 是 |
| sum.dim_IntList，非末维 | `sum_dim` | 1.02× | 24.9 → 92.1 | 否 |
| clamp_min | `clamp_min` | 0.96× | 14.1 → 124.8 | 是 |
| nll_loss_forward | `nll_loss_forward` | 0.62× | 30.1 → 105.1 | 是 |
| log_softmax | `log_softmax` | 0.87× | 13.0 → 73.0 | 否 |
| tanh | `tanh` | 0.81× | 47.0 → 123.9 | 否 |
| neg | `neg` | 1.23× | 11.5 → 129.4 | 是 |
| mul.Tensor（对照） | `mul` | 0.93× | 16.0 → 145.2 | 是 |

`div` 和 NLL 的设备执行时间都缩短了，但单次 wall 增加。以 NLL 为例，v3 的设备耗时从 6.8 降至 4.2 µs，wall 从 30.1 增至 105.1 µs。不同运行的 wall 波动较大，例如 FlagGems 的 `div` 在 v2 为 168.8 µs，在 v3 为 782.7 µs。若调用链或内核有改动，应先在相同形状下复测，再对通过精度检查的候选进行独立进程的整步对照。

### sum 的训练步验证

- [派发普查和整步诊断](results/sumdiag_base_s1.json) 中，单个 micro-batch 前反向共派发 725 次 `sum.dim_IntList`。profiler 覆盖的完整训练步包含 4 次累积和 1 次更新，其中 `sum_dim_kernel_non_inner` 设备累计耗时 **45.7 ms**。该值只描述这一个内核在诊断步内的总耗时。
- 微基准的 5.22×（v2）和 5.46×（v3）仅对应末维归约的 `sum_dim_kernel_inner`。训练步以非末维内核为主。对近似训练形状的 BF16 `[10,454,1024]` 沿 `dim=1` 归约时，设备耗时从 11.0 变为 11.2 µs。脚本只比较输出哈希，**该样本逐位不同，误差幅度及对训练的影响尚未量化**。
- 注册 `sum_dim` 并关闭探针后，取第 6 至 15 步的 wall 中位数。两次运行均慢于历史参考组。参考组来自第 25 轮，未同期复跑。

| 运行 | 整步 P50 | 相对 native（1316.285 ms） | 相对 gems_mul（1327.085 ms） |
|---|---:|---:|---:|
| [gems_sum 第 1 次](results/perf_sum_base_r1_v2.json) | 1524.155 ms | +15.8% | +14.8% |
| [gems_sum 第 2 次](results/perf_sum_base_r2_v2.json) | 1404.790 ms | +6.7% | +5.9% |

整步结果支持淘汰当前 `gems_sum` 配置。末维微基准的耗时比不能解释整个训练步的变化。

### 跟踪项（独立跟踪，不阻塞本轮筛选收尾）

| 跟踪项 | 跟踪入口 | 待解决条件 | 复测方法 |
|---|---|---|---|
| GELU 前向（历史 selective 配置下 GELU 设备总耗时约 4.4×，同输入前向结果一致） | 本 README 第九/二十五轮 + FlagGems 上游 gelu kernel | 厂商/上游 gelu triton kernel 设备端优化 | 热态 shape 设备时长 + 训练步探针（口径在案） |
| GELU 反向（1-ulp 种子放大） | 第二十一~二十三轮重放脚本 + 平台清单（原生 ACLNN 1-ulp 偏离核对） | 原生 ACLNN 对齐精确数学、或精度门改按数学参考（需另行提请确认） | `replay_gelu_bwd.py`（纯 CPU 可复算） |
| F-4（chunk 反向无导数，影响使用 chunk 的小模型全量启用） | 第四轮窄化 + exclude-based 候选（单卡/双卡恢复记录） | FlagGems 注册 chunk 类导数实现 | 现有单卡/双卡 full-enable 用例回归 |
| Recall@K / MRR 业务质量 | issue #4（待标注检索集） | 平台提供获准使用的验证集与评估入口 | 固定 query/语料/标注/预算，按种子配对报告指标 |

## F-4 / F-5 缩小与全尺寸可达性

- **F-4**：全尺寸图 dispatch census `chunk_calls=0`（`results/fs_native_census.json`）——roberta attention 用独立 q/k/v 投影；F-4 只阻断小模型/FlagScale 式图。exclude-based 候选（`enable(unused=["chunk","unsafe_chunk","tensor_split","split_with_sizes_copy"])`）：原始失败小模型单卡（原 rc=1 → 0）与双卡（两 rank 参数 sha 一致）均恢复；梯度对照 5 用例（可整除/不可整除/部分参与/dim1/非方阵，逐 chunk 不同上游梯度）与原生逐位一致。**narrow-based monkeypatch 候选失败**（narrow 同样被注册且无导数，日志归档）。
- **F-5**：非方阵 [37,257] 首错逻辑坐标/stride/错位计数在案；显式 contiguous 后调用正确（复制成本单列）；非均匀上游梯度复测与精度矩阵一致；全尺寸图 `gelu_noncontig_inputs=[]`——不影响全尺寸步。

## 双卡复测

两套配置 2 卡 HCCL DDP × 2 步（第 10/22 轮）：

- **gems_selective + online + fused**（CAND_TREE，`results/fs_ddp_final.rank{0,1}.json` + 复跑 `results/repro/selective_online_fused.rank{0,1}.json`）：两 rank 梯度有限、allreduce 校验通过、**跨 rank 参数 sha 一致**。
- **gems_bwd_only + base + stock**（BASE_TREE，`results/fs_ddp_bwd_only_base_stock.rank{0,1}.json` + 复跑 `results/repro/bwd_only_base_stock.rank{0,1}.json`）：同上 ✓。

第 22 轮诊断运行（`--profile-first-step`）：profiler 包住真实 step-1 前向+反向（梯度累积次数/更新次数/通信顺序不变），每 rank 实际内核事件归档于 `results/repro/*.prof.rank{0,1}.json`——gems_selective 命中 `gelu_none_kernel` + `gelu_backward_none_kernel`（前反向均 triton）；gems_bwd_only 命中 `Enqueue@aclnnGelu`（前向原生）+ `gelu_backward_none_kernel`（反向 triton），路径拆分与配置声明一致。

### 同候选双卡两步证据汇总（gems_bwd_only，BASE_TREE c107b318）

| 项 | 值 / 文件 |
|---|---|
| 源码 / 开关 | BASE_TREE c107b31（无本地改动）· `--config gems_bwd_only --regroup base --no-fused --steps 2` |
| 复现命令 | README 复现节（torchrun 2 卡，输出 `results/repro/bwd_only_base_stock.json`） |
| 每 rank 内核命中 | `Enqueue@aclnnGelu`（前向原生）+ `gelu_backward_none_kernel_rank_1`（反向 triton），`results/repro/bwd_only_base_stock_prof.prof.rank{0,1}.json`（诊断运行 `--profile-first-step`） |
| 每步 reduce 后梯度 | 跨 rank sha 逐步一致 ✓（rank json `grad_sha_after_reduce`） |
| 更新后参数 | 跨 rank sha 逐步一致 ✓（`param_sha_after_step`），梯度有限 ✓，allreduce ✓ |
| 历史同配置 | `results/fs_ddp_bwd_only_base_stock.rank{0,1}.json`（第 10 轮，结论同） |
| 诊断运行的 sync | `results/repro/bwd_only_base_stock_prof.rank{0,1}.json`（profiler 内同步亦全 ✓） |

gems_selective 候选同口径证据：`results/repro/selective_online_fused{,_prof}.rank{0,1}.json` + `results/fs_ddp_final.rank{0,1}.json`。

## 设备异常记录

SPLIT_K 形状 sweep 触发一次向量核异常（M=4096/L=1280，错误码 507035，芯片 3）——单次触发不重试，芯片自恢复（health OK）：`results/device_exception_splitk_sweep.json`。

## 复现

在已配置好 torch_npu 和 CANN 的环境中，将 `FLAGGEMS_SRC` 设为本机 FlagGems 源码的 `src` 目录。从仓库根目录执行以下命令，生成一份模型和输入，再分别运行 3 个独立进程。计时期间关闭精度探针，精度测试需另行去掉 `--no-probe` 并使用独立的输出文件。

```bash
cd validation/ascend-910c-problem29/fullsize
export PYTHONPATH="${FLAGGEMS_SRC:?请设置 FlagGems 的 src 路径}${PYTHONPATH:+:$PYTHONPATH}"
run_dir=$(mktemp -d)
printf '输出目录 %s\n' "$run_dir"
python3 scripts/build_model.py --out "$run_dir/model_init.pt"
python3 scripts/make_inputs.py --trace assets/input_trace_rank0.jsonl --out "$run_dir/inputs.pt"
for round in 1 2 3; do
  for config in native gems_mul; do
    python3 scripts/train_step.py --assets "$run_dir" --config "$config" --regroup base \
      --steps 15 --no-probe --out "$run_dir/${config}_r${round}.json"
  done
done
```

以下历史实验使用默认的 `assets/` 路径。部分脚本会写入 `assets/` 和 `results/` 下的同名文件，建议在独立工作目录运行。

```bash
python3 scripts/build_model.py --out assets/model_init.pt
python3 scripts/make_inputs.py --trace assets/input_trace_rank0.jsonl --out assets/inputs.pt
bash scripts/run_matrix.sh                      # 8 配置 × 3 进程 + 2 个 msprof 泳道
python3 scripts/train_step.py --config native --dispatch-count --steps 1 --out results/fs_native_census.json
ASCEND_RT_VISIBLE_DEVICES=3 PYTHONPATH=/root/FlagGems/src python3 scripts/probe_f4.py
ASCEND_RT_VISIBLE_DEVICES=3 PYTHONPATH=/root/FlagGems/src python3 scripts/probe_f5.py
```

双卡复现（第 22 轮起按实际加载的源码树分列，结果写入独立路径，不覆盖归档）：

```bash
# 对应 fs_ddp_final，使用 CAND_TREE
ASCEND_RT_VISIBLE_DEVICES=2,3 PYTHONPATH=/root/FlagGems-candidate/src torchrun --nproc_per_node=2 \
  scripts/train_step_ddp.py --config gems_selective --regroup online --steps 2 --out results/repro/selective_online_fused.json

# 对应 fs_ddp_bwd_only_base_stock，使用 BASE_TREE
ASCEND_RT_VISIBLE_DEVICES=2,3 PYTHONPATH=/root/FlagGems/src torchrun --nproc_per_node=2 \
  scripts/train_step_ddp.py --config gems_bwd_only --regroup base --no-fused --steps 2 --out results/repro/bwd_only_base_stock.json

# 诊断运行（第 22 轮）：profiler 包住真实 step-1 前向+反向，每 rank 内核事件
#   → <out>.prof.rank{0,1}.json；同一命令加 --profile-first-step 即可
```

GELU backward 真实梯度重放（第 22 轮）：

```bash
ASCEND_RT_VISIBLE_DEVICES=2 PYTHONPATH=/root/FlagGems-candidate/src \
  python3 scripts/capture_gelu_bwd.py --config gems_bwd_only          # 真实五分支损失现场采集 (x, dy, dx) × 5 分支
ASCEND_RT_VISIBLE_DEVICES=2 python3 scripts/replay_gelu_bwd.py --mode native \
  --out results/gelu_bwd_dx_native.pt
ASCEND_RT_VISIBLE_DEVICES=2 PYTHONPATH=/root/FlagGems-candidate/src \
  python3 scripts/replay_gelu_bwd.py --mode gems --out results/gelu_bwd_dx_gems_cand.pt
python3 scripts/replay_gelu_bwd.py --mode compare --native results/gelu_bwd_dx_native.pt \
  --gems results/gelu_bwd_dx_gems_cand.pt --gems-label gems_cand --out results/gelu_bwd_compare_cand.json
# 原生侧采集（第 23 轮）：capture --config native；compare 加 --capture-config native 按实现判定还原
```

第 24 轮配对实验：

```bash
# 最小配置 15 步 loss（同源码/开关对照普通 native）
ASCEND_RT_VISIBLE_DEVICES=2 python3 scripts/train_step.py --config native --regroup base --steps 15 --probe-step 6 --out results/mincfg_native_s15.json
ASCEND_RT_VISIBLE_DEVICES=2 PYTHONPATH=/root/FlagGems/src python3 scripts/train_step.py \
  --config gems_bwd_only --regroup base --steps 15 --probe-step 6 --out results/mincfg_bwd_only_base_s15.json
# 更新精度配对（每次只改一个因素）：--update-precision fp32_master | fp32_state
# 多 seed 任务影响：python3 scripts/build_model.py --seed 20261209 --out assets_seed2/model_init.pt（输入固定）
#   train_step.py ... --model-init assets_seed2/model_init.pt
```

python3 scripts/summarize.py                    # → results/fullsize_summary.json + fullsize_table.md

状态口径：全尺寸对照为平台基线证据，不构成任何 fix 的硬件验收；现有条目维持 `draft / deployable=false / hardware_status=unverified`。

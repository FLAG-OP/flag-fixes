# 全尺寸 BGE-M3 对照（昇腾 910C，第五轮：真实尺寸训练步）

对应 issue #4 第五轮验收口径："在昇腾 910C 上，按 problem29 的 BGE-M3 真实尺寸跑完整训练步，优化前后数值是否对齐、每步节省多少毫秒？固定随机初始化的全尺寸模型即可验收。"

## 资产（全部入库、可复现）

- **模型**：`assets/model_init.pt`（1.14 GB）— XLMRobertaModel 24 层/H1024/16 头/FFN 4096/词表 250002（= BAAI/bge-m3 config），567.8M 参数，bf16，seed 20261208 一次固定随机初始化；`assets/model_init.meta.json`（sha16 `970e1e2c…`）。dropout 关闭（固定随机状态对照）。
- **输入**：`assets/inputs.pt` + `assets/inputs.fingerprints.json` — 60 micro-batch（15 optimizer step × 4 累积，batch 10、每 query 3 负例、anchor/positive/negative_1..3 五分支）；**逐分支 rows/padded_length/有效 token 数取自 kunlunxin 单卡 trace**（`assets/input_trace_rank0.jsonl`，源 c0f19ab8），逐行长度切分与 token ID 为固定合成（seed 42）；**全部配置复用同一份张量**，逐分支 ids/mask sha16 指纹在案。
- 超参 = bge_m3.yaml：temperature 0.05、lr 2e-5、wd 0.01、clip 1.0、max_length 512、bf16。

## 结果表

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

- **重放还原现场**：同实现重放 dx 与训练现场采到的 dx **逐位一致**（5/5 调用，mismatch=0）——采集/重放管线可靠，FlagGems gelu_backward 对相同 (x, dy) 确定性。
- **native 与 FlagGems gelu_backward 不逐位一致**：0.069% 元素有 1 ulp 级位差（≤1.9e-06）。第一分叉在每次调用的第 1~8 个元素。
- **FlagGems 比原生 ACLNN 更接近精确数学**：BF16 舍入的 FP64 参考与 FlagGems dx 几乎完全一致（每调用 0~4 个位差），与 native ACLNN dx 每调用有 ~6.8K 位差——即偏差主要来自原生 kernel 相对精确数学的 1 ulp 偏离，而不是 FlagGems。BASE 与 CAND 两树的 gelu_backward 输出**逐位一致**（48,824,320 位全同）——该差异与候选修改无关。
- 训练路径放大效应不变：每层每次调用 ~6.8K 个 1-ulp 位差 × 24 层 × 5 分支 × 4 累积，经 bf16 参数更新逐步放大（第十四轮 step-6 emb rel-L2 3.88% / logits 0.0206 超差数据仍有效）。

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
| 15 步 loss max_abs（归档 fs_bwd_only_online_fused_r1 vs native r1） | **0.0051** ≤0.01 ✓ |

### 因果链（回答"真实训练的第一次梯度分叉发生在哪里"）

1. step-1 前向：逐位一致（前向全原生，无 FlagGems 命中）
2. **首个分叉 = layer-23 gelu_backward 输出（反向链中第一个 FlagGems 命中点）**：0.069% 元素 1-ulp 位差，每次调用首差在第 1~8 个元素
3. 首步梯度：wgrad 切片 rel-L2 0.3%~1.4%
4. 首步参数增量：1-ulp 级差进入参数
5. step-6：经 5 次 bf16 AdamW 更新混沌放大至 emb rel-L2 3.97% / logits 0.0487，超差
6. 15 步 loss 仍在 0.01 内

### 精度门判定与兼容策略（回答"怎样同时满足多步精度和整步性能"）

相对普通 native（base 布局 + stock AdamW）：step-1 ✓（逐位）、step-6 **✗**（3.97%/0.0487）、15 步 loss ✓（0.0051）——**精度门未达标，无 FlagGems 命中配置可进入第 3 项的三进程性能收敛**（gelu 前向 4.4× 慢且前向输出有差异；其余 pointwise 命中更慢且各带 1-ulp 差）。

**兼容策略判断**：FlagGems gelu_backward 数学上**更准确**（BF16 舍入 FP64 参考对照 0~4 位差/调用 vs native ~6.8K 位差/调用）——轨迹偏离不是 FlagGems 正确性缺陷，而是两实现各距精确数学 ~1.7e-3、彼此差 0.069% 的 1-ulp 种子经 bf16 更新的混沌放大。可行路径：(a) **平台侧修复原生 ACLNN gelu_backward 的 1-ulp 偏离**（两实现同时贴合精确数学后轨迹门自然通过，最小复现 = 本轮重放脚本）；(b) 训练精度门改按数学参考判定（kernel 级 rel-L2 ≤2e-3）+ 明示轨迹混沌放大不可比；(c) 维持现门 → gelu 族训练不可部署。本轮维持 (c) 口径，`deployable=false` 不变；建议平台方按 (a) 跟进原生 kernel。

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

```bash
cd fullsize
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
```

python3 scripts/summarize.py                    # → results/fullsize_summary.json + fullsize_table.md

状态口径：全尺寸对照为平台基线证据，不构成任何 fix 的硬件验收；现有条目维持 `draft / deployable=false / hardware_status=unverified`。

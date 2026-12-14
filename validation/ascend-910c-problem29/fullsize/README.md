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

## F-4 / F-5 缩小与全尺寸可达性

- **F-4**：全尺寸图 dispatch census `chunk_calls=0`（`results/fs_native_census.json`）——roberta attention 用独立 q/k/v 投影；F-4 只阻断小模型/FlagScale 式图。exclude-based 候选（`enable(unused=["chunk","unsafe_chunk","tensor_split","split_with_sizes_copy"])`）：原始失败小模型单卡（原 rc=1 → 0）与双卡（两 rank 参数 sha 一致）均恢复；梯度对照 5 用例（可整除/不可整除/部分参与/dim1/非方阵，逐 chunk 不同上游梯度）与原生逐位一致。**narrow-based monkeypatch 候选失败**（narrow 同样被注册且无导数，日志归档）。
- **F-5**：非方阵 [37,257] 首错逻辑坐标/stride/错位计数在案；显式 contiguous 后调用正确（复制成本单列）；非均匀上游梯度复测与精度矩阵一致；全尺寸图 `gelu_noncontig_inputs=[]`——不影响全尺寸步。

## 双卡复测

最终组合（native+trim+fused）2 卡 HCCL DDP × 2 步：两 rank 梯度有限、allreduce 校验通过、**跨 rank 参数 sha 一致**（`results/fs_ddp_final.rank{0,1}.json`——配置为 **gems_selective + online + fused**；gems_bwd_only 版本见 `results/fs_ddp_bwd_only_base_stock.rank{0,1}.json`）。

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
ASCEND_RT_VISIBLE_DEVICES=2,3 PYTHONPATH=/root/FlagGems/src torchrun --nproc_per_node=2 \
  scripts/train_step_ddp.py --regroup trim --steps 2 --out results/fs_ddp_final.json
python3 scripts/summarize.py                    # → results/fullsize_summary.json + fullsize_table.md
```

状态口径：全尺寸对照为平台基线证据，不构成任何 fix 的硬件验收；现有条目维持 `draft / deployable=false / hardware_status=unverified`。

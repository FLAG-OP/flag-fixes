# 全尺寸 BGE-M3 对照（昇腾 910C，第五轮：真实尺寸训练步）

对应 issue #4 第五轮验收口径："在昇腾 910C 上，按 problem29 的 BGE-M3 真实尺寸跑完整训练步，优化前后数值是否对齐、每步节省多少毫秒？固定随机初始化的全尺寸模型即可验收。"

## 资产（全部入库、可复现）

- **模型**：`assets/model_init.pt`（1.14 GB）— XLMRobertaModel 24 层/H1024/16 头/FFN 4096/词表 250002（= BAAI/bge-m3 config），567.8M 参数，bf16，seed 20261208 一次固定随机初始化；`assets/model_init.meta.json`（sha16 `970e1e2c…`）。dropout 关闭（固定随机状态对照）。
- **输入**：`assets/inputs.pt` + `assets/inputs.fingerprints.json` — 60 micro-batch（15 optimizer step × 4 累积，batch 10、每 query 3 负例、anchor/positive/negative_1..3 五分支）；**逐分支 rows/padded_length/有效 token 数取自 kunlunxin 单卡 trace**（`assets/input_trace_rank0.jsonl`，源 c0f19ab8），逐行长度切分与 token ID 为固定合成（seed 42）；**全部配置复用同一份张量**，逐分支 ids/mask sha16 指纹在案。
- 超参 = bge_m3.yaml：temperature 0.05、lr 2e-5、wd 0.01、clip 1.0、max_length 512、bf16。

## 结果表

见 `results/fullsize_table.md`（`scripts/summarize.py` 生成）与上级 README「全尺寸 BGE-M3 对照」节。要点：

| 配置 | p50 ms/步 | Δ vs native | 数值 |
|---|---:|---:|---|
| native | 1315.7 | — | 基准（15 步 loss 轨迹跨进程逐步一致） |
| FlagGems full enable | 首错退出 | — | **F-6**：`linear_backward` autotune 选中 SPLIT_K 配置、flagtree-ascend 拒绝 kwarg（`results/splitk_traceback.json`） |
| gems_selective | 1561.4 | +18.7% | step-1 前向与 native 逐位一致；15 步 loss 差 ≤0.109 |
| native + AdamW fused | 1290.6 | −1.9% | 同前向；opt 40.8→10.7 ms |
| native + trim（负例按组裁剪） | 1010.5 | **−23.2%** | padding 60.0%→4.0%；显存 20.09→13.36 GB |
| **native + trim + fused（最终组合）** | **986.0** | **−25.1%** | 10.1 queries/s |

## F-4 / F-5 缩小与全尺寸可达性

- **F-4**：全尺寸图 dispatch census `chunk_calls=0`（`results/fs_native_census.json`）——roberta attention 用独立 q/k/v 投影；F-4 只阻断小模型/FlagScale 式图。exclude-based 候选（`enable(unused=["chunk","unsafe_chunk","tensor_split","split_with_sizes_copy"])`）：原始失败小模型单卡（原 rc=1 → 0）与双卡（两 rank 参数 sha 一致）均恢复；梯度对照 5 用例（可整除/不可整除/部分参与/dim1/非方阵，逐 chunk 不同上游梯度）与原生逐位一致。**narrow-based monkeypatch 候选失败**（narrow 同样被注册且无导数，日志归档）。
- **F-5**：非方阵 [37,257] 首错逻辑坐标/stride/错位计数在案；显式 contiguous 后调用正确（复制成本单列）；非均匀上游梯度复测与精度矩阵一致；全尺寸图 `gelu_noncontig_inputs=[]`——不影响全尺寸步。

## 双卡复测

最终组合（native+trim+fused）2 卡 HCCL DDP × 2 步：两 rank 梯度有限、allreduce 校验通过、**跨 rank 参数 sha 一致**（`results/fs_ddp_final.rank{0,1}.json`）。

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

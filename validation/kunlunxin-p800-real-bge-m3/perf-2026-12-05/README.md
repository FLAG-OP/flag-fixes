# Issue #9 后续：真实 BGE-M3 完整 optimizer step 性能对照（2026-12-05）

本报告回答：在昆仑芯 P800 上，最终优化配置相对 native，每个完整 optimizer step 省多少
时间、吞吐提高多少，独立运行是否稳定。**结论先行：没有收益，最终 `all` 配置显著回退。**

- 单卡完整 step：native **2653.9 ms / 15.07 samples/s**；final `all` **6122.4 ms /
  6.53 samples/s**，时间 **+130.7%**、吞吐 **-56.7%**。
- 三卡 native FSDP2：**4710.9 ms/step / 25.47 samples/s**；final `all` **26554.5 ms /
  4.52 samples/s**，时间 **+463.7%**、吞吐 **-82.3%**。
- 分解：GEMM **-1.3%** 时间、glue **-2.9%**、fused AdamW **-0.6%**；GELU **+129.2%**
  是主因。三卡 FSDP2 下 fused AdamW 未启用（DTensor guard），`all` 实际是 GELU+GEMM。
- 因此 #17 的单 micro-batch `918.1 → 761.7 ms` 不能外推到完整 step；真实长度分布下
  GELU 的完整前反向回退把 GEMM/glue 的小收益完全淹没。

## 方法

- 原始 FlagScale trainer 组件（`build_retrieval_model`、trainer loss、`build_optimizer`），
  `bge_m3.yaml`，batch 10、梯度累积 4、`max_samples=600`，真实 T2Ranking 长度分布。
- 单卡：卡 6，1 process；三卡：卡 3/4/5，3-rank FSDP2，`XPU_EVENT_KL3_ENABLE=0`。
- 每个配置 **3 次独立进程**；每次使用 **fresh** `TRITON_CACHE_DIR` / `FLAGGEMS_CACHE_DIR` /
  `TORCH_EXTENSIONS_DIR`，先跑 6 个 prewarm steps 覆盖 shape，再重置 loader 跑 6 个
  measured steps。第一次 prewarm step 记为 cold；measured steps 的 p50/p95 见汇总。
- 完整 step 包含 4 个 micro-batch 的前向/反向、clip、`optimizer.step()` 和
  `torch.cuda.synchronize()`；无 profiler。
- 单卡每 step 40 samples；三卡每 step 120 global samples。
- 结果目录：`results/summary.json`、`results/single/*/run*.json`、
  `results/fsdp2-3proc/*/r*/rank*.json`；命令行日志在 `logs/`。

## 单卡完整 step（3 次独立运行）

| 配置 | 三次 median (ms) | 汇总 median | p95 | samples/s | 时间 vs native | 吞吐 vs native | fused AdamW |
|---|---|---:|---:|---:|---:|---:|---|
| native | 2648.8 / 2664.3 / 2653.9 | 2653.9 | 2898.4 | 15.07 | — | — | no |
| gemm | 2623.3 / 2612.8 / 2618.5 | 2618.5 | 2843.7 | 15.28 | **-1.3%** | **+1.4%** | no |
| gelu | 6073.7 / 6179.4 / 6082.6 | 6082.6 | 6903.2 | 6.58 | **+129.2%** | **-56.3%** | no |
| glue | 2564.1 / 2577.9 / 2580.9 | 2577.9 | 2902.0 | 15.52 | **-2.9%** | **+3.0%** | no |
| opt | 2648.7 / 2635.1 / 2637.4 | 2637.4 | 2890.1 | 15.17 | -0.6% | +0.7% | yes |
| all (final) | 6344.8 / 6088.9 / 6122.4 | 6122.4 | 6881.4 | 6.53 | **+130.7%** | **-56.7%** | yes |

- cold step：native 2.83–2.99 s；gelu 47.6–48.1 s；all 48.3–48.8 s。GELU 的冷启动
  编译/首次 shape 代价约 45 s。
- 完整 epoch prewarm 诊断（gelu，15 个 prewarm steps 覆盖全部 shape 后再测 6 步）：
  cold 48.0 s，steady median **6073.3 ms**，与 6-step prewarm 相同，说明
  **不是预热不足，稳态 kernel 本身就慢**。
- 单卡 `all` 三次范围 6088.9–6344.8 ms（约 4.2% 波动），native 2648.8–2664.3 ms
  （约 0.6%）；回退远大于运行间波动。

## 三卡 FSDP2（3 次独立运行）

| 配置 | 三次 median (ms) | 汇总 median | p95 | samples/s | 时间 vs native | 吞吐 vs native | fused AdamW |
|---|---|---:|---:|---:|---:|---:|---|
| native | 4710.9 / 4713.0 / 4706.9 | 4710.9 | 5114.1 | 25.47 | — | — | no |
| all (final) | 26985.4 / 26182.3 / 26554.5 | 26554.5 | 37921.9 | 4.52 | **+463.7%** | **-82.3%** | no（DTensor guard） |

- native 三次范围 4706.9–4713.0 ms（0.13%），`all` 26182.3–26985.4 ms（3.0%）。
- `all` cold 56.2–57.8 s；6 个 warmup steps 仍为 40–56 s，measured 6 步从 38.5 s
  降到 15.6 s，仍远高于 native 4.7 s；这是 GELU shape 编译/稳态回退与 PCIe XCCL 回退
  叠加的结果。
- 三卡 `all` 未启用 fused AdamW（FSDP2 DTensor 参数布局触发 stock path），因此三卡
  回退来自 GELU/GEMM，不是 fused optimizer。

## 与已有证据的关系

- #17 的 `918.1 → 761.7 ms` 是**单 micro-batch、预热后的 forward+backward**，不是完整
  optimizer step；本报告实测完整 step 为 **2653.9 → 6122.4 ms**，方向相反。
- #17/早前 native 三卡 `4.68 s/optimizer step` 与本报告 native `4.71 s` 一致。
- 本报告 GELU 的稳态完整 step 已 6.08 s，是 native 2.65 s 的 2.3 倍；之前 300 步
  31–35 s/step 还叠加了每个新 shape 的编译代价。即使把编译预热到覆盖全部 shape，GELU
  仍显著慢于 native。
- #17 的 quality-v1 点估计仍成立（检索质量与 native 接近），但性能验收不能通过。

## 结论与建议

1. **最终 `all` 配置不能作为性能优化合入**：单卡 +130.7% 时间、-56.7% 吞吐；三卡
   +463.7% 时间、-82.3% 吞吐。GEMM/glue/fused AdamW 的小收益不足以抵消 GELU。
2. 单卡可考虑的净收益项只有 **glue（-2.9%）** 和 **GEMM（-1.3%）**，需在更大负载和
   至少三次独立运行下继续验证；GELU 需要 kernel owner 修复后才能重新进入最终配置。
3. 三卡性能仍受 `no XPULINK ring found -> PCIE fallback` 限制；本报告不能代表 XPULINK
   正常时的通信效率。
4. 建议 Issue #9 的完成标准中，性能项继续保持 **FAIL**；质量项按 quality-v1 点估计
   记录，但不能替代性能结论。

## 复现

```bash
# 单卡 6 配置 × 3 次
bash scripts/run_perf_single.sh
# 三卡 native/all × 3 次
bash scripts/run_perf_3proc.sh
python3 scripts/perf_summarize.py --root results --out results/summary.json
```

配置/版本/设备/缓存策略见 `env_record.json`。所有原始逐步 wall 在
`results/single/*/run*.json` 与 `results/fsdp2-3proc/*/r*/rank*.json`。

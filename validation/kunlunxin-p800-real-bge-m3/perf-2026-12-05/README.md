# Issue #9 后续：真实 BGE-M3 完整 optimizer step 性能对照（2026-12-05，修正版）

> **修正说明**：本目录初版报告过 single-card `+130.7%`、三卡 `+463.7%` 的回退。
> 复核后确认这两个数都是**基准 harness 的错误**，不是 final 配置的真实性能：
>
> - 单卡 `+130.7%`：runner 的 `PYTHONPATH` 少了 `/workspace/FlagGems-fixed/src`，
>   实际加载的是 `site-packages` 里的 stock `flag_gems 5.0.0`。stock
>   `gelu_backward_none` 用 `pow(x, 2.0)`，在 XPU3 上 lowered 成 libdevice `pow`，
>   反向 kernel 每步 **3919.0 ms**，是 native **483.3 ms** 的 **8.1×**。
> - 三卡 `+463.7%`：`fsdp2_profile_step.py` warmup 后**没有 reset loader**，
>   measured steps 用了新的 micro-batch/shape，fixed GELU 在计时区间内继续做
>   shape-JIT。第一个 measured step 38.5 s；加 `--reset-loader` 后 **4.77 s**，
>   6 步稳定在 4.53–4.77 s。
>
> **修正后的结论**：final `all`（fixed FlagGems GELU + FAST GEMM + fused AdamW）
> 单卡 **2431.5 ms vs native 2653.9 ms（-8.4% 时间，+10.9% 整窗口吞吐）**；
> 三卡 **4809.1 ms vs native 4828.5 ms（-0.4% 时间，约 -0.05% 整窗口吞吐，中性）**。
> 严格数值判据仍 FAIL，quality-v1 点估计 PASS。Issue #9 保持 open。

## 1. 单卡 kernel 归因：为什么 stock FlagGems 会 +130.7%

同一完整 step（4 个 micro-batch、含 clip + optimizer + synchronize）在
`XPU_ENABLE_PROFILER_TRACING=1 XPU_CUPTI_ENABLE_DEVICE=0` 下各 profiler 一次。
三次运行使用相同的真实 BGE-M3 负载、相同的 600-sample 子集、相同的 6 步 prewarm。

| kernel / 指标 | native | stock FlagGems 5.0.0 | fixed FlagGems |
|---|---:|---:|---:|
| GELU forward `gelu_*` | 276.95 ms | 174.66 ms | 174.66 ms |
| GELU backward `gelu_*` | 483.28 ms | **3919.02 ms** | **231.97 ms** |
| GELU fwd+bwd | 760.23 ms（33.1%） | 4093.68 ms（72.7%） | 406.63 ms（20.9%） |
| 全 step device 合计 | 2297.04 ms | 5630.66 ms | 1943.12 ms |
| profiled wall | 2962.4 ms | 6234.6 ms | 2742.4 ms |

- stock 与 fixed 的 **forward kernel 完全相同**（都是 `gelu_none_kernel_rank_1`，
  174.66 ms），只有 backward 不同。stock 的完整 step device 时间比 native 多
  **3333.6 ms**，其中 GELU backward 一项就多 **3435.7 ms**；其余 kernel
  （GEMM、attention、cast/transpose、reduce）逐项相同（±0.2 ms）。
- stock 生成的 `gelu_backward_none` 计算：
  ```python
  scale2 * x_fp32 * tl.exp(-pow(scale1 * x_fp32, 2.0))
  + 0.5 * erf(scale1 * x_fp32) + 0.5
  ```
  fixed 改为：
  ```python
  scaled = scale1 * x_fp32
  scale2 * x_fp32 * tl.exp(-scaled * scaled)
  + 0.5 * erf(scaled) + 0.5
  ```
  `pow(x, 2.0)` 不是乘法：XPU3 的 Triton lowering 把它变成 libdevice `pow`。
  fixed 去掉这个调用后，backward 从 3919.0 ms 降到 232.0 ms（**16.9×**），
  比 native 的 483.3 ms 还快 **2.1×**。
- 这个差异不是 shape 编译：stock/fixed 使用相同的 shape、相同的 cache 策略；
  forward 时间和所有非 GELU kernel 完全一致。也不是主机侧 launch：device 时间
  的增加（+3333.6 ms）与 wall 的增加（+3272.2 ms）基本相等，wall-device gap
  没有变大。

### 1.1 为什么 runner 会加载错树

单卡 runner 给 `gelu`/`all` 的命令是：

```bash
PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale \
  python3 perf_step_bench.py ... --flaggems-root /workspace/FlagGems-fixed/src
```

`--flaggems-root` 在 `perf_step_bench.py` 里只用于 `source_hashes()` 记录文件哈希，
**不会修改 `sys.path`**。因此 `import flag_gems` 命中了
`/root/miniconda/.../site-packages/flag_gems`。日志可以直接区分：

- 初版 stock 运行：`new kernel: registered at .../site-packages/flag_gems/__init__.py`
- corrected 运行：`new kernel: registered at /workspace/FlagGems-fixed/src/flag_gems/__init__.py`

canonical 的 `ablation_configs.sh` 对 `config_gelu` / `config_all` 的定义是
`PYTHONPATH=$FS:$FG`（`FG=/workspace/FlagGems-fixed/src`），初版 perf runner
没有照这个定义设置。corrected runner 已改为显式把 fixed 树放在 `PYTHONPATH`。

- **元数据陷阱**：初版 stock JSON 的 `source_hashes.flaggems_gelu` 也是 fixed 哈希
  （`e9c72e...`），因为 runner 把 `--flaggems-root` 指向了 fixed；这个字段只记录
  “请求的”树，**不证明 import**。实际 import 以
  `results/flaggems_import_provenance.json` 里的 `registered at` 为准：stock 是
  `site-packages/flag_gems`，fixed 是 `/workspace/FlagGems-fixed/src/flag_gems`。
  corrected 脚本已新增 `flaggems_actual` 字段，直接记录真实 import 路径。

## 2. 修正后的单卡完整 step（3 次独立运行）

每个配置 3 个独立进程，每次 fresh `TRITON_CACHE_DIR` / `FLAGGEMS_CACHE_DIR` /
`TORCH_EXTENSIONS_DIR`；6 个 prewarm steps 后 reset loader，再测 6 个 measured
steps；完整 step 含 4 个 micro-batch 的前向/反向、clip、`optimizer.step()` 和
`torch.cuda.synchronize()`；无 profiler。

| 配置 | 三次 median (ms) | 汇总 median | p95 | 整窗口 samples/s | 时间 vs native | 整窗口吞吐 vs native | fused AdamW |
|---|---|---:|---:|---:|---:|---:|---|
| native | 2648.8 / 2664.3 / 2653.9 | 2653.9 | 2898.4 | 14.99 | — | — | no |
| gemm | 2623.3 / 2612.8 / 2618.5 | 2618.5 | 2843.7 | 15.23 | -1.3% | +1.6% | no |
| glue | 2564.1 / 2577.9 / 2580.9 | 2577.9 | 2902.0 | 15.29 | -2.9% | +1.9% | no |
| opt | 2648.7 / 2635.1 / 2637.4 | 2637.4 | 2890.1 | 15.10 | -0.6% | +0.7% | yes |
| gelu_fixed | 2425.5 / 2483.5 / 2478.1 | 2478.1 | 2601.0 | 16.40 | **-6.6%** | **+9.4%** | no |
| **all_fixed (final)** | **2383.7 / 2431.5 / 2433.3** | **2431.5** | **2539.6** | **16.63** | **-8.4%** | **+10.9%** | **yes** |

- `all_fixed` 相对 `gelu_fixed` 再省 1.9%：FAST GEMM（-1.3%）+ fused AdamW（-0.6%）
  的小收益叠加；整窗口吞吐 16.40 → 16.63（+1.4%）。
- `samples/s` 是**整窗口**口径：3 次 × 6 个 measured steps × 40 samples = 720 samples，
  除以 18 个 step 的总 wall；不是中位步折算。
- 三次运行波动：native 2648.8–2664.3 ms（0.6%）；`all_fixed`
  2383.7–2433.3 ms（2.1%）。-8.4% 的收益大于运行间波动。
- cold step：fixed GELU 仍约 45–47 s（每个新 shape 的 Triton 编译/首次执行）。
  这是真实的部署成本，短作业需要预热；长时间训练会摊薄。稳态 measured steps
  已不受它影响。

### 2.1 初版 stock 结果（保留作为 harness 错误证据，不是 final 配置）

| 配置 | 三次 median (ms) | 汇总 median | 整窗口 samples/s | 时间 vs native | 说明 |
|---|---|---:|---:|---:|---|
| gelu (stock) | 6073.7 / 6179.4 / 6082.6 | 6082.6 | 6.41 | +129.2% | 加载了 site-packages stock |
| all (stock) | 6344.8 / 6088.9 / 6122.4 | 6122.4 | 6.37 | +130.7% | 加载了 site-packages stock |

这两行**不能**用来评价 final 配置；它们量化的是 stock `pow` backward 的代价。

## 3. 修正后的三卡 FSDP2（3 次独立运行，reset loader）

三卡用卡 3/4/5，`XPU_EVENT_KL3_ENABLE=0`，3-rank FSDP2，每步 120 global samples。
每个配置 3 个独立进程；6 个 warmup steps 后 **reset loader**，再测 6 个 measured
steps。`--reset-loader` 是本轮新增的修正：warmup 已经覆盖 batches 0–23 的全部
shape，measured 必须复用这些 shape，不能继续消费 batches 24–47 触发新的 JIT。

| 配置 | 三次 median (ms) | 汇总 median | p95 | 整窗口 samples/s | 时间 vs native | 整窗口吞吐 vs native | fused AdamW |
|---|---|---:|---:|---:|---:|---:|---|
| native_reset | 5335.4 / 4661.1 / 4828.5 | 4828.5 | 5494.3 | 24.22 | — | — | no |
| **all_reset (final)** | **5412.2 / 4706.1 / 4809.1** | **4809.1** | **5445.5** | **24.21** | **-0.4%** | **约 -0.05%** | no（DTensor guard） |

- 配对差异（同一轮的 all vs native）：`+1.4% / +1.0% / -0.4%`，中位数 **+1.0%**；
  汇总 median 差 -0.4%。两个方向都有，差异小于运行间波动，结论是**中性**：
  没有 +463.7% 的回退，也没有可宣称的多卡收益。
- 整窗口吞吐 24.224 → 24.213 samples/s（约 -0.05%）；每个 distributed step 只计
  一次 120 global samples，步 wall 取三个 rank 的最大值。
- 三次运行波动很大：native 4661.1–5335.4 ms（约 14%），all 4706.1–5412.2 ms
  （约 15%）。同一轮的 native/all 差异（≤1.4%）远小于轮间波动，所以只能用
  配对比较，不能拿不同轮的绝对值比。
- 三卡 `all` 的 fused AdamW 仍因 DTensor guard 未启用；`all_reset` 的
  `optimizer_impl.fused=false`。

### 3.1 初版 no-reset 结果为什么是 +463.7%

`fsdp2_profile_step.py` 初版在 warmup 后没有重置 `stream`，measured steps 从
batch 24 继续。fixed GELU 和 FAST GEMM 对每个新的 padded length 都要编译新的
Triton/FAST kernel，这些编译发生在**计时区间内**；native 用厂商预编译 kernel，
不受影响。于是同一份代码出现了：

| 协议 | all 的 6 个 measured steps (ms) | median |
|---|---|---:|
| 初版 no-reset | 38498 / 29008 / 28407 / 25564 / 22516 / 15624 | 26554.5 |
| corrected reset | 4773 / 4644 / 4571 / 4535 / 4570 / 4589 | 4580.0（诊断轮） |

- no-reset 的 measured steps **单调下降**，没有到稳态；38.5 s 不是 GELU 的稳态
  device 时间，而是新 shape 的 JIT/首次执行。
- reset 后第一个 measured step 就从 38.5 s 降到 4.77 s，6 步平稳。
- 因此初版 `+463.7%` 不能作为 final 配置的回退证据；它是 measured 窗口里
  混入了 shape-JIT。corrected runner 已加 `--reset-loader`，并把该行为写进
  `fsdp2_profile_step.py` 的参数。

## 4. 与 #17 / 之前 trace 的关系

- #17 的 `918.1 → 761.7 ms`（native → GELU+GEMM）是**单 micro-batch、预热后的
  forward+backward**，不是完整 optimizer step。它的 GELU kernel 是
  `gelu_backward_none_kernel_rank_1` 93.7 ms + `gelu_none_kernel_rank_1` 70.4 ms，
  native 是 197.9 + 113.5 ms；这组数与 fixed 树的 ~2× GELU 加速一致。
- #17 的 trace 日志显示 `registered at /workspace/FlagGems-fixed/src/flag_gems`，
  即它用的是 fixed 树；初版 perf runner 用的是 stock 树。两者结论相反，
  根因是 **stock vs fixed**，不是 shape 或 warmup。
- 完整 step 的结论仍不能从单 micro-batch 外推：#17 的 12% 单 batch 收益，在
  单卡完整 step 上是 -6.6%（gelu_fixed）/-8.4%（all_fixed）；三卡被 FSDP2/PCIe
  XCCL 摊薄到中性。

### 4.1 quality-v1 证据复用（PR #17）

本轮 `all_fixed` 与 PR #17 的 300 步 `all` 是同一组 kernel/优化器配置：

| 项 | PR #17 `all` | 本轮 `all_fixed` |
|---|---|---|
| FlagScale `train_retrieval.py` | `7444a914…` | `7444a914…` |
| `flagscale/train/utils/flaggems.py` | `725d26f9…` | `725d26f9…` |
| fixed GELU source | `e9c72e11…` | `e9c72e11…` |
| `FLAGGEMS_INCLUDE` | `gelu,gelu_backward` | `gelu,gelu_backward` |
| `XMLIR_MATMUL_FAST_MODE/TUNE` | `1 / 1` | `1 / 1` |
| `FLAGSCALE_ADAMW_FUSED` | `auto → fused=True` | `auto → fused=True`（单卡） |

- PR #17 的 quality-v1 是 **300 步 × 3 seed、9 组点估计全部 PASS**；严格逐步数值
  轨迹仍 **FAIL**。判据 owner-approved（2026-12-04），证据：
  [quality_verdict.json](https://github.com/FLAG-OP/flag-fixes/blob/main/validation/kunlunxin-p800-real-bge-m3/results/numerics-2026-12-03-quality-300step/quality_verdict.json)、
  [PR #17](https://github.com/FLAG-OP/flag-fixes/pull/17)、
  [round-2026-12-02/README.md](https://github.com/FLAG-OP/flag-fixes/blob/main/validation/kunlunxin-p800-real-bge-m3/round-2026-12-02/README.md)。
- 质量实验使用 `bge_m3.yaml` 的 cosine schedule + 200 warmup steps；性能窗口用固定
  学习率（不建 scheduler），只测 step 成本。两者共享模型/数据/loss/optimizer 配置，
  差异只在 schedule/eval/checkpoint 这些不测的环节。
- 三卡 `all_reset` 的 fused AdamW 因 DTensor guard 为 `false`，因此上面的质量证据
  只对应单卡 `all_fixed`；三卡只报告性能，不外推质量。
- 计时程序复用 trainer 的 `init_distributed`、`build_retrieval_model`、
  `build_split_loaders`、`loss_for_batch`/`embedding_loss`、`build_optimizer`、
  `autocast_context` 和（三卡）`parallel.apply_fsdp2`；它不跑 `train_retrieval.py`
  的 main loop。因此这是**等价训练路径的 step-level benchmark**，不是端到端
  trainer 跑分。

## 5. 结论与建议

1. **撤回**初版“final `all` 没有收益、显著回退”的结论。两个回退数分别是
   stock-vs-fixed FlagGems 和 no-reset-JIT 的 harness 错误。
2. final `all`（fixed FlagGems GELU + FAST GEMM + fused AdamW）在单卡是明确的
   小收益：**-8.4% 时间 / +10.9% 整窗口吞吐**（3 次独立运行）。
3. 三卡 FSDP2 是**中性**：-0.4% 时间 / 约 -0.05% 整窗口吞吐，配对差异中位数
   +1.0%，小于 14% 的轮间波动。不能宣称多卡收益；XCCL 仍是
   `no XPULINK ring found -> PCIE fallback`。
4. 严格数值判据仍 **FAIL**；quality-v1 点估计仍 **PASS**（见 #17）。
   fixed FlagGems 是性能 workaround，严格 kernel 数值修复仍归 vendor/FlagGems；
   Issue #9 保持 open。
5. 后续性能报告必须：
   - 按 `ablation_configs.sh` 的 `PYTHONPATH=$FS:$FG` 显式加载 fixed FlagGems；
     `--flaggems-root` 只用于哈希，不改变 import；
   - 多卡 measured 窗口前 reset loader（`--reset-loader`），否则会把 shape-JIT
     算进稳态；
   - 单卡/三卡都用同一份数据窗口做配对比较，不能拿不同轮的绝对值比。

## 6. 汇总口径与失败传播

### 6.1 三卡按 rank 最大值、整窗口吞吐

- 每个 3-card 配置 3 次独立运行；每次 6 个 measured steps。
- 对第 i 步，取 `max(rank0.wall[i], rank1.wall[i], rank2.wall[i])` 作为该 step 的
  wall；不只用 rank0。p50/p95 在 18 个 max-rank step wall 上计算。
- headline = 3 次运行的 per-run median 的中位数。
- 整窗口吞吐 = `3 × 6 × 120 = 2160` global samples / 18 个 max-rank step wall 的
  总和；每个 distributed step 只计一次 120 samples，不按 rank 重复计。
- 单卡同理：`3 × 6 × 40 = 720` samples / 18 个 step wall 的总和。

参考核对（已归档数据）：

| 完整训练步 | native → 优化，三轮步耗时中位数的中位数 | native → 优化，整窗口吞吐 |
|---|---:|---:|
| 单卡 | 2653.9 → 2431.5 ms（-8.4%） | 14.99 → 16.63 samples/s（+10.9%） |
| 三卡 FSDP2 | 4828.5 → 4809.1 ms（-0.4%） | 24.22 → 24.21 samples/s（约 -0.05%） |

生成命令：

```bash
python3 scripts/perf_summarize.py --root results --out results/summary.json
```

脚本默认读 `results/single` 和 `results/fsdp2-reset3`；缺少任一 run/rank/step 会
非零退出（`--allow-incomplete` 仅用于诊断），不会静默使用旧文件。

### 6.2 runner 失败传播

三个 runner 都：

- 子任务先写到 `.staging/<cfg>/runN`（单卡）或 `.staging/<cfg>/rN`（三卡）；
- 只有子任务退出 0、文件 mtime 不早于本次启动、且 JSON 完整性检查通过后，才
  发布到正式 `runN.json` / `rN/`；
- 失败/超时/不完整时删除 staging，正式路径保持缺失；旧文件在运行前已删除；
- 子任务失败记录到统一 `FAILED_RUNS`，最后非零退出；
- 支持 `BATCH=...` 按实验批次隔离输出。

汇总脚本按编号精确枚举 `run1..runN` / `r1..rN`，忽略 `run2.backup.json` 之类的
备份；缺号时报 `missing expected file(s): [.../run3.json]` 并非零退出，不会用
backup 凑满轮次。

CPU 验收用例：

- `scripts/test_runner_failure.sh`：
  1. 失败前不写：旧 JSON 被删、整套非零、后续 run 仍产生新文件；
  2. **先写完整 JSON 再退出 23**：staging 不发布，正式 `gelu_fixed/run1.json`
     缺失，单独跑汇总也非零；
  3. 三卡同样覆盖“先写完整 rank 再退出 23”；
  4. 删除 `native/run3.json`、保留 `run2.backup.json`：汇总报缺少 `run3.json`；
  5. 完整批次仍能重建归档值（`all_fixed` 2431.5 ms、三卡 4828.45 ms）。
- `scripts/test_tempdir_guard.sh`：让 `mktemp` 返回非零，脚本在注册清理/写测试
  文件之前立即失败。

日志：`logs/runner_failure_test.log`、`logs/tempdir_guard_test.log`、
`logs/summarizer_missing_run.log`、`logs/summarizer_missing_rank.log`。

## 7. 复现

> `scripts/` 是 as-run 副本；`perf_step_bench.py` / `perf_profile_step.py` /
> `bge_numerics_common.py` 仍按实验环境从 `/workspace/evidence`、`/workspace/FlagScale*`、
> `/workspace/FlagGems-fixed/src` 读取，便于与运行日志逐行对应。

```bash
# 单卡：native/gemm/glue/opt + corrected gelu_fixed/all_fixed。
# run_perf_single.sh 的 gelu/all 故意用 stock 树复现 harness 错误，最终配置用 fixed runner。
BATCH=results/single bash scripts/run_perf_single.sh
BATCH=results/single bash scripts/run_perf_single_fixed.sh

# 三卡：native_reset/all_reset 各 3 次（warmup 6 + measured 6 + reset loader）
BATCH=results/fsdp2-reset3 bash scripts/run_perf_3proc_reset3.sh

# 失败传播 CPU 验收（预置旧 JSON + 第一次子任务返回 23）
bash scripts/test_runner_failure.sh

# kernel 归因：归档的 gelu_fixed（fixed FlagGems，GELU-only，无 FAST/fused）
XPU_ENABLE_PROFILER_TRACING=1 XPU_CUPTI_ENABLE_DEVICE=0 \
PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale:/workspace/FlagGems-fixed/src \
GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0 CUDA_VISIBLE_DEVICES=6 \
python3 scripts/perf_profile_step.py --label gelu_fixed --out results/profile \
  --flagscale-root /workspace/FlagScale --flaggems-include gelu,gelu_backward --prewarm 6

# 汇总：默认读 results/single 与 results/fsdp2-reset3；
# 缺少 run/rank/step 时非零退出，不会静默复用旧文件。
python3 scripts/perf_summarize.py --root results --out results/summary.json
```

- 归档日志 `logs/profile_gelu_fixed.log` 的 `new kernel: registered at
  /workspace/FlagGems-fixed/src/flag_gems/__init__.py` 是实际加载 fixed 树的证据；
  `results/flaggems_import_provenance.json` 汇总了 stock/fixed 的 `registered at`。
- 归档的 `results/profile/gelu_fixed.json` 生成于 `flaggems_actual` 字段加入之前，
  该轮以日志为准；新跑的 profile JSON 会直接带 `flaggems_actual.module` 和
  `gelu_sha256`。
- 如果要复现 `all_fixed` profile，改成 `--label all_fixed`、
  `FLAGSCALE_ADAMW_FUSED=auto`、`XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1`，
  并检查 JSON 的 `optimizer_impl.fused`；归档的 `gelu_fixed` 是 GELU-only，用来
  隔离 GELU kernel。

配置/版本/设备/缓存策略见 `env_record.json`；单卡/三卡的 warmup、measured、reset-loader 协议见 `results/protocol.json`。原始逐步 wall：

- corrected 单卡：`results/single/{gelu_fixed,all_fixed}/run*.json`
- 初版 stock 单卡：`results/single/{gelu,all}/run*.json`（harness 错误证据）
- corrected 三卡：`results/fsdp2-reset3/{native_reset,all_reset}/r*/rank*.json`
- 初版 no-reset 三卡：`results/fsdp2-3proc/*/r*/rank*.json`（JIT 证据）
- kernel profile：`results/profile/{native,gelu,gelu_fixed}.json`
- 三卡 reset 汇总：`results/fsdp2_reset3_summary.json`
- batch shape 分布：`results/batch_shapes.json`

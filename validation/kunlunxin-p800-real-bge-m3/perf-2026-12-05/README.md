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
> 单卡 benchmark **2431.5 ms vs native 2653.9 ms（-8.4% 时间，+10.9% 整窗口吞吐）**；
> 原始入口 **2450.6 ms vs native 2812.2 ms（-12.9% 时间，+11.8% 整窗口吞吐）**；
> 三卡 **4809.1 ms vs native 4828.5 ms（-0.4% 时间，约 -0.05% 整窗口吞吐，中性）**。
> 严格 300 步判据仍 FAIL，但本轮证明连 vendor `fused=True` AdamW 也 FAIL；
> 唯一 PASS 是全 native、unfused、FAST off 基线。quality-v1 9/9 仅对应旧
> `all_fixed`；新 `all_bwd` quality 待测。Issue #9 保持 open。

> **Status**: `draft / deployable=false / hardware_status=unverified`。**严格安全主机
> 调度候选 `strict_safe_host`（§4.2.5）在隔离窗口（无 watcher 事件）完成固定三对
> 复测，满足单卡阶段验收判据**：三 seed 严格 300 步（loss/param/max_abs 全 0）、
> quality-v1 3/3（deltas 0）、负例回归 / 短测通过；隔离复测 3 对 each 5 预热+50 计时步，
> **三对各自窗口与合计均改善**：off 412973.2 → on 404927.6 ms（**−1.95%**，
> 150/150 步更快，paired diff median **−43.6 ms**，吞吐 **+1.99%**），各对
> −1.90% / −2.52% / −1.41%，收益 1.95% 大于同期 off 三窗口波动 1.36%；on 无慢步
> （最大 3193.7 ms；仅 off pair2 一步 4136.8 ms）。训练进程内包装已记录实际加载模块
> 哈希、解析开关与逐 step 实际消费批次/特征指纹，六 run 一致且全部校验为真。
> 首轮 v3 长窗口受外部 watcher 干扰（合计 −1.89% 但 pair1 +0.41%，慢步与 watcher
> 事件高度相关、原因待确认）保留为历史/全部尝试；旧 15-step A/B 修正口径保留对照。
> 多卡 PENDING/平台阻塞；旧 `all_fixed` 3 卡 5/5 仅旧配置；Issue #9 保持 open，
> 等待 owner 阶段复审。

> **多卡现状（2026-12-24 最终口径，覆盖下方所有"多卡 PENDING/平台阻塞"字样）**：
> 早前"卡 1/2/4/5/7 device-sync 挂起、卡 6 corrupted chunks、卡 0,3 两卡 FSDP2
> 240s 超时"等记录混入**探针 rank 挤卡 bug**（所有 rank 写死 `cuda:0`，
> torchrun 不切分 CVD → 无卡间链路）。改用 LOCAL_RANK 选卡后：**2 卡集合通信
> 6/6 通过**（卡 0,3，含 6.3M/132.7M 正确性校验）；**2 卡 FSDP2 开关全关/全开
> 六运行完整跑通**，train_loss 0.859472 / test_loss 0.780884 逐位一致；2 卡
> off/on A/B 三对合计 **-0.48%**（on 719.79 s vs off 723.25 s，150 配对步，
> 各对 -2.30%/+1.37%/-0.46%），落在 off 基线波动 **1.49%** 内、方向不一致 →
> **稳定收益未证实**，三开关默认关闭。3 卡：集合通信 5/6，`all_gather` 3-rank
> 挂起（卡组 0,3,5 与 5,6,7 皆挂）→ 3 卡 FSDP2 **未测**；卡 1/2/4 待管理员
> reset。明细：`../results/multi_card/device_health_2026-12-18.json`
> `current_status_2026-12-24`、`../ladder-2card-2026-12-24/ab_summary.json`。
## 0. Issue #9 整体验收摘要

| Issue #9 完成标准 | 判定 | 证据 |
|---|---|---|
| 1. 原始 BGE-M3 入口、配置、版本、命令可复现 | **PASS** | §8 原始入口表、源码哈希、输入指纹、`scripts/run_trainer_entry.sh` |
| 2. GELU/cast/GEMM 优化前后同批耗时与占差距比例 | **PASS（归因）** | §9 分类表：GELU -353.8 ms、GEMM -68.4 ms、cast +10.8 ms；GELU 占 device 降幅 81.2% |
| 3. 优化后 3 次独立运行稳定改善且正确性门槛通过 | **PASS（隔离复测满足单卡验收判据）** | §4.2.5：隔离窗口固定三对 v4（每对 5 预热+50 计时步）三对各自窗口与合计均改善：off 412973.2→on 404927.6 ms（−1.95%，150/150 步更快，吞吐 +1.99%，paired diff median −43.6 ms），各对 −1.90%/−2.52%/−1.41%，收益超过同期 off 窗口波动 1.36%；on 无慢步。3 seeds×300 步严格 loss/param/max_abs=0、quality-v1 3/3 deltas 0、负例回归 exit=0；归档用新 dtype/计数检查复核 PASS。首轮 v3 受外部 watcher 干扰结果（合计 −1.89%，pair1 +0.41%）保留为历史/全部尝试。旧 kernel 候选仍严格 FAIL，仅作诊断 |
| 4. 未优化项、回退、适用 shape/dtype、多卡限制 | **旧 3 卡 final 5/5；新候选多卡 PENDING/平台阻塞** | §4.4 native 10/10、旧 combo 5/5；新 `strict_safe_host` 单卡隔离复测通过；多卡刷新探针仅卡 0/3 通过，1/2/4/5/7 device-sync 挂起、卡6 corrupted chunks；卡0,3 两卡 FSDP2 240s 超时未到 optimizer step（faulthandler 两处 rank 最后阶段），3 卡新候选未跑；§9 cast/transpose/attention 未融合；`deployable=false`、`hardware_status=unverified`。**（判定与证据列均属历史记录：12-24 已更正——多卡读数混入探针挤卡 bug，现状见文首「多卡现状」）** |

**A–E 范围**：

| 项 | 状态 | 证据 |
|---|---|---|
| A 真实对象/基线 | PASS | 原始入口 native/stock/fixed/all 3 次 + 输入指纹；batch 10、accum 4、600 samples/rank |
| B GELU | 性能 PASS；严格数值 FAIL | 原始入口 -12.0%；fixed GELU backward 232 ms vs native 483 ms；stock `pow` +135% |
| C cast/transpose | 已测量、未融合 | 255.6→266.4 ms/step，约占 device 14%；本 PR 未改 kernel |
| D GEMM | 小收益；严格数值 FAIL | FAST 1/1 device -68.4 ms；原始入口 gemm-only -0.7%；quality-v1 PASS |
| E 组合/多卡 | 单卡新候选 **PASS（隔离复测满足单卡验收判据）**；旧 3 卡 **PASS（final 5/5）**；新候选多卡 PENDING/平台阻塞 | 隔离 v4：150/150 配对步更快，三对与合计均改善（−1.95%）；严格 3/3、quality 3/3、负例 exit=0；首轮 v3 受 watcher 干扰保留为历史；旧 all_fixed -12.9%；旧 3 卡 native 10/10、combo 5/5；多卡 PENDING 字样属历史，12-24 已更正（见文首「多卡现状」） |

**最新候选（§4.2.5，最终源码）**：`strict_safe_host`（pinned async H2D +
event 释放 + fast attention-mask 同步移除 + 共享 LossWindow defer）不改变任何
模型/算子数值路径：step0 logits/grad/param delta 全 0，3 seeds 300 步严格轨迹
逐位相同 PASS 且每步 checks/diagnostics 全 0，quality-v1 3/3 deltas 0（按
checkpoint digest 绑定），负例回归 exit 0 / 短测通过。**隔离窗口固定三对 v4 复测**：
三对各自窗口与合计均改善，off 412973.2→on 404927.6 ms（**−1.95%**，150/150 步更快，
吞吐 **+1.99%**，各对 −1.90%/−2.52%/−1.41%，收益超过同期 off 窗口波动 1.36%；
on 无慢步），在训练进程内记录实际加载模块哈希/解析开关/逐 step 消费批次与特征指纹，
六 run 校验全部一致。满足单卡阶段验收判据，申请 owner 复审/归档；代码默认开关仍为 0，
`draft / deployable=false / hardware_status=unverified`，多卡独立 PENDING。
首轮 v3 长窗口受外部 watcher 干扰（合计 −1.89%、pair1 +0.41%，慢步与 watcher 事件
高度相关、原因待确认）保留为历史/全部尝试；旧 15-step A/B 修正口径保留对照。
此前 tokenization 线程预取、Q/K/V 预转均 REJECTED；布局 trace 确认 transpose/cast
为 vendor linear 内部。旧 `all_fixed` 3 卡 5/5 仅历史对照；vendor dW GEMM/fused QKV
与 bf16 直通接口仍待厂商。Issue #9 保持 open。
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

### 4.2 严格 300 步轨迹与 3 卡质量边界

**严格轨迹（kernel 诊断，FAIL）**：同 seed native 复跑（native_r2）的 300 步
loss/param/grad 摘要逐项相同，噪声底为 0。

| seed | loss max rel (gemm/gelu/all) | final param l2_rel (gemm/gelu/all) | max_abs (gemm/gelu/all) |
|---|---|---|---|
| 42 | 10.63% / 9.19% / 11.08% | 1.54% / 1.42% / 1.72% | 1.65e-3 / 1.55e-3 / 1.71e-3 |
| 43 | 7.19% / 5.41% / 8.73% | 1.50% / 1.53% / 1.55% | 1.51e-3 / 1.49e-3 / 1.45e-3 |
| 44 | 17.43% / 2.87% / 5.42% | 1.34% / 1.36% / 1.44% | 1.61e-3 / 1.57e-3 / 1.56e-3 |

- 判据：loss 相对差 ≤2%，final param l2_rel ≤1%，max_abs ≤1e-3；三 seed 的 G/M/A
  全部 FAIL。运行中 `grad_nonfinite=0`、`params_nonfinite=0`、
  `optimizer_state_nonfinite=0`；没有非有限值。严格 FAIL 是 kernel 级数值偏差，
  不是任务质量或训练稳定性失败。

**首超差步与同状态 GELU 重放（seed 42，300 步，input fingerprint `3b1d68c2266f2e0e`）**：

- GELU-only 首次超过 2%：**step 130**（0.823709 → 0.852860，rel 3.54%）；
  GEMM 首次超过 2%：step 171（2.98%）；最终 combo 首次超过 2%：step 201
  （2.90%）。
- **重要更正**：两条轨迹在 **step 0** 就已经不同（loss 1.257288 vs 1.256592，
  rel 0.055%；pre-clip grad norm 12.088 vs 12.276；grad/param/state digest
  均不同）。step 130 只是累计差异首次越过 2% 阈值，不是首次分歧。
- **同状态 GELU 重放（P800 卡 3，bf16）**：从 native step129 状态（step130）
  和初始状态（step0）运行实际训练前向/反向，hook 保存 GELU 层输入 x 与同一
  上游梯度 dy；对 layers 6/10/11、最大/最小 padded call（L=512/492 与 L=12），
  分别在两个独立进程用 native 与 fixed FlagGems 计算 forward y 和 backward dx。
  结果不是零差，而是 bf16 末位级差异：
  - step0 large：y rel_L2 5.7e-6–1.3e-5、max_abs 1.5e-5、equal_frac
    0.980–0.990；dx rel_L2 8.7e-6–1.65e-5、max_abs 1.5e-8–6.0e-8、
    equal_frac 0.967–0.977。
  - step0 small：y rel_L2 6.9e-6–1.3e-5；dx rel_L2 3.1e-6–1.5e-5、
    equal_frac 0.930–0.956。
  - step130 large：y rel_L2 5.7e-6–1.25e-5；dx rel_L2 7.9e-6–1.09e-5、
    equal_frac 0.969–0.979。
  **修正**：此前 CPU 上的 `rel_l2=0` 是张量留在 CPU/回退的假象，不能用于
  P800 判定；P800 上有 ~1e-5 的 GELU fwd/bwd 差异。它仍远小于 step130 的
  12.5× 梯度比，step130 是累计状态差异而非 GELU backward 爆炸；“GELU
  backward 最早放大器”仍撤回，但 GELU 不能说完全无差异。
  卡 6 上同形状随机 bf16 GELU backward 会 299/挂起，已排除为设备故障；上述
  结果来自健康卡 3。
- **同树 step0 单变量对照**（`results/trainer-3card-recovered/step0-same-tree/compare.json`）：
  同一 FlagScale 源码、同一模型/优化器初态、同一 4 个 batch/RNG，FAST 关闭、
  AdamW 固定 fused=0；独立进程只切换 native vs fixed GELU。结果复现历史
  seed42 step0 差异：loss **1.257288 → 1.256592**（abs 6.96e-4，rel
  0.0554%），pre-clip grad norm **12.0858 → 12.2735**（rel 1.55%）；4 个
  micro-batch 的 logits rel_L2 **0.263–0.300%**、max_abs 0.125；
  pre-clip grad 全量 diff rel_L2 **22.76%**、max_abs 0.409；参数增量
  rel_L2 **43.41%**、max_abs 6.1e-5、equal_frac 99.37%。**只切 GELU
  就复现了 step0 分歧，GELU 实现是 step0 的真实来源**；单个 GELU 调用
  ~1e-5 的差通过整网/损失放大到 0.3% logits、22.8% 梯度差。step130 的
  12.5× 仍是 130 步累计状态差，不是单步 backward 爆炸。
- **首次差异层**（`step0-same-tree/layer_trace_compare.json`）：embedding 完全
  相同；layer0 rel_L2 5.5e-5–6.8e-5，**layer1 0.0010–0.00126**、max_abs
  0.026–0.085，layer15 0.7–1.76%。五个字段的第一个 >1e-4 层都是 layer1。
  layer1 backward（`layer1_backward_compare.json`）：grad_output rel_L2
  2.69%、grad_input 2.37%，max_abs 1.53e-4/1.18e-4。
- **按调用配对（layer0/1）**（`results/step0-gelu-calls-gpu-2026-12-11/gelu_calls_compare.json`）：
  按 micro0/字段/层/调用序号配对 layer0、layer1 的 5 个字段（共 10 个 call）。
  **修正**：此前 `dx rel_L2 2.0e-6–5.9e-6` 是 CPU-native vs GPU-fixed 的混合
  比较（native 在 CPU 上算），已撤回。现在同一组捕获的 x/dy 在同一张 P800 上
  分别计算 native `F.gelu`/autograd 与 fixed FlagGems，并在计算前断言
  device=cuda、dtype=bf16、x/dy 指纹不变；反向记录按字段+调用序号绑定。
  结果：y rel_L2 **3.79e-6–7.62e-6**、equal **0.9737–0.9789**；dx rel_L2
  **5.33e-6–2.26e-5**、max_abs **4.77e-7**、equal **0.7986–0.9474**。
  10/10 call 的 `y_model_sha16` 与 GPU native replay 相同。layer0 输出已有
  差异，layer1 首次超过 1e-4。
- **真正的按层 native 回退**（`step0-same-tree/fallback_variants.json`）：
  FlagGems off + 仅指定层保留 native、其余层显式调用 fixed FlagGems GELU。
  - layer1 native：loss 1.253308（rel 0.3166%，更差），完整梯度向量差
    22.76%→14.80%，参数增量 43.41%→36.69%，logits 0.273–0.339%；
  - layer0 native：loss 1.257031（0.0204%），完整梯度差 19.91%，参数增量
    40.67%，logits 0.276–0.311%；
  - layer0+1 native：loss 1.256714（0.0457%），完整梯度差 **12.82%**
    （最好），参数增量 **34.99%**，logits 0.264–0.340%。
  单独/两层回退能缩小梯度向量与参数增量差，但没有把 loss/logits 拉回
  native；说明多个层都有贡献，局部回退不足以消除差值。手写 `erf` 回退的
  完整梯度差 51.09%，更差，已结束。需要 vendor 内核数值修正或更系统的
  多层/fwd-bwd 分离回退，再跑同批整步与 300 步。严格 FAIL 保留。
- **前向/反向拆分**（`step0-same-tree/gelu_impl_isolation.json`）：同一初态/
  批次/RNG，全 24 层只切换 GELU 前向或反向实现：
  - **native forward + fixed backward**：loss **1.257288（rel 0）**、4 个
    micro-batch logits **完全相同**；pre-clip grad norm 12.0879（rel
    0.0177%），完整梯度向量差 **0.97%**、参数增量 7.93%；
  - **fixed forward + native backward**：loss 1.256592（rel 0.0554%）、
    logits 0.263–0.300%、完整梯度差 22.83%、参数增量 43.47%，与 fixed
    全局基本一致。
  因此 **step0 的 loss/logits 差异完全来自 GELU forward；backward 只贡献约
  1% 的梯度向量差**。最佳配置级回退是“native forward + fixed backward”，
  可在保留 FlagGems backward 的同时把 step0 loss/logits 拉回 native；但
  300 步复测仍在 step 162 越过 2%，backward 累积同样 FAIL（§4.2.1）。
- **step0 复现命令**（FAST 关闭、AdamW `FLAGSCALE_ADAMW_FUSED=0`；初始
  fingerprint `e35c08498bd855bb`，源码哈希见 `step0-same-tree/{native,fixed}.json`）：

  ```bash
  python3 scripts/step0_prepare.py --out /tmp/step0/initial.pt --tree /workspace/FlagScale
  PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale \
    python3 scripts/step0_run.py --initial /tmp/step0/initial.pt \
    --out .../native.json --save-state .../native.pt \
    --mode native --tree /workspace/FlagScale
  PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale:/workspace/FlagGems-fixed/src \
    python3 scripts/step0_run.py --initial /tmp/step0/initial.pt \
    --out .../fixed.json --save-state .../fixed.pt \
    --mode fixed --tree /workspace/FlagScale
  python3 scripts/step0_compare.py --native .../native.pt --fixed .../fixed.pt \
    --native-json .../native.json --fixed-json .../fixed.json --out .../compare.json
  # 按层回退：--fixed-gelu-except 1 / 0 / 0,1
  # 前向/反向拆分：--gelu-mix native_fwd_fixed_bwd | fixed_fwd_native_bwd
  # paired calls：
  python3 scripts/step0_gelu_calls.py --mode native \
    --initial /tmp/step0/initial.pt --out .../gelu_calls_native.json \
    --save .../gelu_calls_native.pt --tree /workspace/FlagScale
  PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale:/workspace/FlagGems-fixed/src \
    python3 scripts/step0_gelu_calls.py --mode fixed \
    --initial .../gelu_calls_native.pt --out .../gelu_calls_fixed.json \
    --save .../gelu_calls_fixed.pt --tree /workspace/FlagScale
  python3 scripts/step0_calls_compare.py --native-calls .../gelu_calls_native.pt \
    --fixed-state .../gelu_calls_fixed.pt --out .../gelu_calls_compare.json
  ```

  `step0_gelu_calls.py` 的 native 分支只捕获 x/y/dy；fixed 分支复用同一组
  x/dy，在同一张 P800 上同时计算 native `F.gelu`/autograd 和 fixed FlagGems，
  计算前断言 device=cuda、dtype=bf16、x/dy 指纹不变；`step0_calls_compare.py`
  会校验 layer/call/field 绑定、shape 和输入指纹。此前 CPU-native vs GPU-fixed
  的 dx 比较已撤回。

  `step0_compare.py` 会报 key/shape/call-count 不一致；零参考范数且候选非零
  计入 `zero_ref_nonzero` 并保留绝对差。汇总区分
  `grad_norm_rel`（范数大小）、`grad_vector_rel_l2`（完整梯度向量）和
  `param_delta_rel_l2`（长期参数增量）。
- P800 重放元数据：trajectory input fingerprint `3b1d68c2266f2e0e`、
  device `cuda:0`（物理卡 3，PCI `0000:2e:00`）、dtype bf16、shape
  [10,512,4096]（large）/ [10,12,4096]（small）、source hashes 与
  `flaggems_actual` 均写入 `gelu-backward-replay/p800_replay_summary.json`。
  CUPTI/profiler 在该运行时不可用，`expected_aten_calls` 仅记录
  `aten::gelu`/`aten::gelu_backward` 预期分派，实际 CUDA 注册日志
  （`new kernel: registered at ...`）在 per-run log 中另列，不是 vendor
  kernel symbol；该限制已显式标注。卡 6 上同形状随机 bf16 GELU backward 出现 299/挂起，
  已作为设备故障排除。
- step130 的 native/GELU 紧凑捕获（loss 0.823709 / 0.852860、pre-clip grad
  10.234 / 128.218、update 0.0143542 / 0.0126196）是**两个已分叉参数状态**
  之间的比较，只说明累计差异；LayerNorm weight 39× 等 outlier 不是 GELU
  backward 的 kernel 归因。GEMM/combo 的 step130 aggregate 仍来自同一 300 步
  轨迹（gemm 0.825919/12.3226/0.014210；combo 0.823547/39.8741/0.012763）。
- 首个可观察差异在 step0；同树单变量对照证明只切 GELU 就复现 step0 的
  loss/grad/logits/参数增量差异，因此 GELU 实现是 step0 的真实来源，而不是
  GELU 之外的 tree 差异。step130 的 12.5× 是累计状态差。首次差异层为 layer1；
  前向/反向拆分进一步表明 **loss/logits 差异完全来自 GELU forward，backward
  只贡献约 1% 的完整梯度向量差**。严格 FAIL 仍保留（forward GELU 与 FAST
  GEMM 两处），见 §4.2.1。
- 证据：`results/trainer-3card-recovered/numerics-300step-divergence.json`、
  `numerics-step130/`、`gelu-backward-replay/`（step0/step130 forward/backward
  compare）；脚本 `numerics_trajectory_capture.py`、`compare_step130.py`、
  `numerics_gelu_replay_capture.py`、`numerics_gelu_backward_replay.py`、
  `numerics_gelu_forward_compare.py`、`step0_prepare.py`、`step0_run.py`、
  `step0_compare.py`、`step0_layer_trace.py`、`step0_layer1_backward.py`、
  `step0_gelu_calls.py`、`step0_calls_compare.py`、
  `trajectory_candidate_compare.py`；数据
  `step0-same-tree/{compare,fallback_variants,gelu_impl_isolation,
  gelu_calls_compare,layer_trace_compare,layer1_backward_compare}.json`。
- **step130 比较表 CPU 重建**（干净检出，无需 GPU）：

  ```bash
  CUDA_VISIBLE_DEVICES= python3 scripts/compare_step130.py \
    --native results/trainer-3card-recovered/numerics-step130/native.json \
    --gelu results/trainer-3card-recovered/numerics-step130/gelu.json \
    --trajectory-step130 results/trainer-3card-recovered/numerics-step130/trajectory-step130.json \
    --out results/trainer-3card-recovered/numerics-step130/compare.json
  ```

  预期 `checks` 六项全 true，`logits.micro0.logits_norm_rel=0.002146`。
  已在 PR 分支的干净归档（导出后无 `.git`/无现场缓存）执行同一命令，结果
  checks 全 true、micro0 rel 0.002146，与归档一致。GEMM/combo 只从
  `trajectory-step130.json` 引用同一 FAST cache 的 300 步 aggregate，不再要求
  不存在的 `gemm.json`/`all.json` 捕获。

- 旧 `all_fixed` 的 quality-v1 9/9（见 §4.1）与严格轨迹 FAIL 并存；新
  `all_bwd` 的 quality 尚未运行，需单独补测；quality-v1 用于
  端到端任务质量，严格轨迹保留为 kernel 级数值诊断。P800 同状态重放显示
  GELU 有 ~1e-5 小差；同树 step0 单变量对照证明只切 GELU 就能复现 step0
  分歧，GELU 是 step0 来源；step130 的 12.5× 是累计状态差。

**3 卡训练/验证结果与输入划分**：

- native 3 卡原始入口（FSDP2，600 samples/epoch，batch 10，accum 4）在
  **2026-12-04 历史运行**完成 15 个 optimizer steps：`train_loss=0.755804`、
  `validation_loss=1.272060`、`test_loss=1.276933`，`world_size=3`
  （`results/trainer-entry-3card/native_3card_metrics.json`）。
- `data.max_samples=600` 是**每 rank**的上限：rank 各 600 行、60 micro-batches、
  15 optimizer steps；全局训练 1800 行，每 optimizer step 120 global samples；
  validation/test 各 256 行/rank（全局 768）。rank0/1/2 的 step6 输入指纹分别为
  `c4559eb3…` / `db6335c9…` / `3cd7ea41…`（`results/trainer-entry-3card/input_split.json`、
  `input-fingerprint-rank{0,1,2}.json`）。
- **2026-12-08 上午复测：3 卡整体验收 BLOCKED（历史；下午已由 §4.4 恢复）**。final 配置（fixed GELU + FAST +
  fused auto；DTensor guard 下 fused=false）在第一个 optimizer step 触发
  `_ALLGATHER_BASE` 600 s watchdog（`SeqNum=26`，`NumelIn=88,483,842`）。按复审决策
  矩阵又跑了 **native 同入口**（80 samples/rank，无 FlagGems/FAST/fused）：
  **native 也在首步超时**（`SeqNum=18`，`NumelIn=4,204,892`，`NumelOut=12,614,676`，
  `Timeout(ms)=600000`），没有打印 optimizer_step。
- **rank2（物理卡 5）是首个设备异常**：`CUDA_VISIBLE_DEVICES=3,4,5` 映射为
  rank0→3、rank1→4、rank2→5；FSDP2 ready 后 271.8 s，rank2 在 XLM-R attention 输出
  的 LayerNorm 处报 `KL3 status=702 / kernel 714 / launch timeout`，栈在
  `embedding_batch` forward；rank1/0 在 **390.3 s 后**才报 `SeqNum=18`
  all-gather watchdog。其他 rank 的 all-gather 是等待 rank2 的次级错误，LayerNorm
  是首个观察点，根因仍待定位。时间线/rank 映射：
  `results/trainer-3card-blocked/timeline.json`。
- final combo 的日志 SHA-256 `2b12a43…` 与 2026-12-07 的
  `all_reset_3card_r1.log` 完全相同；它是 **2026-12-07 的 600 samples/rank、
  eval_max=64 运行**，不是本轮 80 samples/rank 的重跑。摘要已改写日期/配置/
  samples/证据来源。
- 同尺寸/同拓扑的独立 3-rank all-gather（bf16、cards 3/4/5、XCCL PCIe）正常：
  4,204,892 → 0.58–0.82 s；88,483,842 → 0.010 s（计时前后 `cuda.synchronize`，
  输出校验 all==1）。因此 **raw all-gather 不是瓶颈**；rank2 首个 LayerNorm 设备
  异常才是首要观察点。实际生效的 WorkXCCL timeout 仍是 600,000 ms；sitecustomize
  请求 30 min、`TORCH_XCCL_HEARTBEAT_TIMEOUT_SEC=1800` 都没有改变该值。
- 失败运行的实际消费：input trace 显示每个 rank 只消费了 **2 个 micro-batch
  （各 20 rows）**；faulthandler 栈停在第一个 forward 的 `embedding_batch`，没有
  optimizer step。文件：`results/trainer-3card-blocked/rank*_input.jsonl`、
  `logs/trainer-3card-blocked/{native_notrace,final_combo_timeout,allgather_probe,faulthandler_native}.log`。
**健康卡组尝试（2026-12-08）**：

| 物理卡组 | rank 映射 | 拓扑 | 配置 | 最后完成 | 首个错误/指标 |
|---|---|---|---|---|---|
| 3/4/5 | 0→3, 1→4, 2→5 | PCIe，无 XPULINK | native 80/8 | 无 optimizer step | rank2(card5) LayerNorm 702/714 @+271.8 s；rank1/0 all-gather SeqNum=18 @+390.3 s |
| 3/4/6 | 0→3, 1→4, 2→6 | PCIe，无 XPULINK | native 80/8、600/256、warm retry | 无 optimizer step | 全 rank `_ALLGATHER_BASE` SeqNum=13/28，4,204,892/12,614,676，600 s；无 rank 设备错误 |
| 2/3/6 | 0→2, 1→3, 2→6 | PCIe，无 XPULINK | native 80/8 | 无 optimizer step | 全 rank SeqNum=4，4,204,892/12,614,676，600 s |
| 3/4/6 always-sync | 0→3, 1→4, 2→6 | PCIe，无 XPULINK | native 80/8，`gradient_sync_disabled→nullcontext` | 无 optimizer step | 全 rank SeqNum=4，600 s；梯度同步开关不是原因 |

- 单卡 rank2 首输入（同一 loader batch、seed 固定、`CUDA_LAUNCH_BLOCKING=1`、
  forward+backward+sync）loss 全卡相同 **0.959863**，但 wall：card3 **1.250 s**、
  card6 **1.267 s**、card2 6.066 s、card5 32.734 s、card4 **50.878 s**、card7
  timeout 180 s、card0 error 299、card1 corrupted/hang。**只有卡 3/6 是快卡**；
  card2 可用但慢，card4/5 慢 25–40×，0/1/2/7 故障/超时。
- 结论（2026-12-08 上午）：**当时没有一组三卡能跑通 native 原始入口**；raw
  all-gather（同尺寸/拓扑）正常，单卡 rank2 输入正常，`gradient_sync_disabled`
  开关也不是原因。阻塞在 trainer/FSDP2 的 collective 路径。该结论已被 §4.4 的
  workaround 推翻：native/FAST 恢复，GELU-only/combo 也已跑通。
- **卡组/负载限定（复审 2026-12-08 10:35）**：4/5 当时的 SMI 同时显示 100%
  利用率、39–51 GiB，不能排除共享负载/残留作业；4/5 的 50.9/32.7 s 不是干净的
  设备测量，不能归为设备故障。卡 2 在空闲窗口完成了首输入 fwd/bwd（6.066 s，
  首次），随后作为 3 卡成员通过 native 10/10，不能与 0/1/7 的故障并列。0/1/7 才是
  故障/超时；卡 2 只是比 3/6 慢。卡组/映射/首错汇总见
  `results/trainer-3card-blocked/group_table.json`、`logs/card-health/`。
- 上午的 3 卡只报告性能中性（§3）和训练边界；**不宣称 3 卡质量**。quality-v1
  证据只对应单卡最终配置。3 卡 fused AdamW 实际关闭，XCCL 为 PCIe fallback。

#### 4.2.1 GELU 前向/反向拆分、候选回退与 300 步复测（2026-12-10）

**step0 单变量拆分**（同树 `a6ee9d70…`、同初态/4 个 micro-batch/RNG，FAST 关闭、
AdamW unfused；`step0-same-tree/gelu_impl_isolation.json`）：

| 变体 | loss rel | logits rel_L2 | 完整梯度向量 rel_L2 | 参数增量 rel_L2 |
|---|---:|---:|---:|---:|
| fixed 全局（fwd+bwd） | 0.0554% | 0.263–0.300% | 22.76% | 43.41% |
| **native fwd + fixed bwd** | **0** | **0** | **0.97%** | **7.93%** |
| fixed fwd + native bwd | 0.0554% | 0.263–0.300% | 22.83% | 43.47% |

- loss/logits 差异完全来自 GELU forward；backward 只贡献约 1% 的完整梯度向量差。
  最佳配置级回退是 `FLAGGEMS_INCLUDE=gelu_backward`（native forward）。
- 手写 `erf` 和按层 native 回退都不能把 loss/logits 拉回 native；上述拆分给出了
  唯一能把 step0 loss/logits 归零的局部回退。
- profile 拆分（卡 5，同一步）：native GELU forward 277.0 ms / backward 483.3 ms；
  fixed forward 174.6 ms / backward 231.9 ms。**forward 省 102.4 ms，backward
  省 251.4 ms**；仅用 fixed backward 可保留 GELU 总节省 353.8 ms 的 71%。

> 上一节及下面“按层 native 回退”均为 **step0 单步**结果，不代表 300 步轨迹；
> 300 步结论以本节表格为准。

**300 步严格轨迹**（seed 42，当前树 `a6ee9d70…`，input fingerprint
`3b1d68c2266f2e0e`，trajectory-v1 阈值；原生 baseline 本次同树重跑）：

| 配置 | loss max rel | 首超 2% | final param l2_rel (max/391) | max_abs | verdict |
|---|---:|---:|---:|---:|---|
| `gelu_bwd_only`（native fwd + fixed bwd，unfused，FAST off） | 8.16% | step 162（2.26%） | 1.63% | 1.52e-3 | FAIL |
| `strict_safe_fused`（同上 + fused AdamW，FAST off） | 8.37% | step 133（2.17%） | 1.73% | 1.54e-3 | FAIL |
| **`strict_native_fused`（全 native 算子 + fused AdamW，FAST off）** | **3.87%** | **step 150（2.33%）** | **1.47%** | **1.49e-3** | **FAIL** |
| `all_bwd`（native fwd + fixed bwd + fused + FAST，seed42） | 10.19% | step 130（3.34%） | 1.62% | 1.41e-3 | FAIL |
| 参考 `gemm_fast0`（native 算子，FAST off，unfused） | 0 | — | 0 | 0 | PASS（逐位相同） |
| 参考 native（unfused，FAST off，本次同树） | 0（自身） | — | 0 | 0 | PASS（同 seed 逐位相同） |
| 参考 `gelu`（fixed fwd+bwd，历史） | 9.19% | step130 | 1.42% | 1.55e-3 | FAIL |

- `all_bwd` seed42 已在 step 130 越过 2%，按“任一 seed 越界即未通过”即可判定
  该配置未通过三 seed 验收，未再跑 43/44。
- `gelu_bwd_only` step0 loss/logits 与 native 完全相同，但 300 步内 loss 相对差
  仍在 **step 162 首次超过 2%**（2.26%），最终 max 8.16%、param l2_rel 1.63%、
  max_abs 1.52e-3，三项均 FAIL。forward 只决定 step0 的初始分歧；backward 的
  bf16 末位差在 300 步累积后同样越过严格阈值。
- **关键对照**：`strict_native_fused` 不含任何 FlagGems/FAST kernel，仅把
  vendor stock AdamW 换成 vendor `fused=True` AdamW；step0 loss/grad 与 native
  完全相同，但仍在 **step 150 首次超过 2%**（2.33%），最终 max 3.87%、
  param l2_rel 1.47%、max_abs 1.49e-3，三项 FAIL。**因此 300 步 2%/1%/1e-3
  轨迹阈值连厂商自己的 fused AdamW 都过不了**；它是 bf16 训练混沌放大的诊断，
  不能作为 FlagGems GELU/FAST 单独的归因门槛。
- 本次同树 native 300 步与历史 native（`numerics-2026-12-03-300step-s42`）
  的 300 个 step loss/param/grad digest、input fingerprint、initial/final
  digest **逐项相同**，噪声底仍为 0；`gemm_fast0`（native 算子、FAST off、
  unfused）也与 native 逐位相同。
- 结论：唯一能通过严格 300 步的配置是 **全 native、unfused、FAST off** 的
  基线本身；已测加速候选（fixed GELU fwd/bwd、fixed GELU bwd、FAST、fused AdamW 及其组合）
  都会因 bf16 末位差在 300 步内越过阈值。严格 FAIL 保留为 kernel 级诊断，
  但不能据此宣称 only FlagGems 数值不合格；quality-v1 9/9 与任务级结果仍是
  验收依据。

**三 seed 复核（42/43/44，300 步）**：对最小加速候选 `gelu_bwd_only`
（native fwd + fixed bwd，unfused，FAST off）和 vendor fused-only 对照
（全 native 算子 + fused AdamW，FAST off）各跑三个 seed：

| 候选 | seed | loss max rel | 首超 2% | param l2_rel (max/391) | max_abs | verdict |
|---|---:|---:|---:|---:|---:|---|
| `gelu_bwd_only` | 42 | 8.16% | step 162 | 1.63% | 1.52e-3 | FAIL |
| `gelu_bwd_only` | 43 | 3.42% | step 65 | 1.29% | 1.56e-3 | FAIL |
| `gelu_bwd_only` | 44 | 4.05% | step 178 | 1.39% | 1.56e-3 | FAIL |
| `strict_native_fused` | 42 | 3.87% | step 150 | 1.47% | 1.49e-3 | FAIL |
| `strict_native_fused` | 43 | 16.51% | step 65 | 1.52% | 1.49e-3 | FAIL |
| `strict_native_fused` | 44 | 3.05% | step 191 | 1.46% | 1.50e-3 | FAIL |

- 历史 native 的 seed 43/44 同 seed 复跑同样逐位相同（noise floor 0）；本次
  candidate 的 input fingerprint/initial param 与对应 native 一致。
- 最小 GELU backward 候选在 **42/43/44 三个 seed 全部 FAIL**，first-over 分别在
  step 162/65/178（2.26%/2.47%/2.09%），max loss 8.16%/3.42%/4.05%。vendor
  fused-only 对照也在 **42/43/44 全部 FAIL**：first-over 150/65/191
  （2.33%/2.71%/2.91%），max 3.87%/16.51%/3.05%。因此最小 GELU backward
  加速本身就不满足严格 300 步；再叠加 FAST/fused 只会增加扰动，不会恢复精度。
  `all_bwd`（seed42）也在 step 130 越过 2%，max 10.19%。唯一严格 PASS 仍是
  全 native、unfused、FAST off 基线。

- 表中 `param l2_rel` 是 **391 个可训练张量中最大的逐张量相对 L2**；`max_abs`
  是所有张量的最大绝对差。4.5 GB/份的 `final.pt` 不入库，由
  `numerics_trajectory.py --save-final <path>` 生成；归档的
  `final_compare_*.json` 记录逐张量最大值和 last-step `param_sha_16`，平台侧
  可用同一 seed/脚本重建并用该 digest 校验；本轮逐 seed `final.pt` 路径见
  `results/gelu-split-2026-12-10/final_state_paths.json`。

**质量映射**：旧 `all_fixed`（fixed GELU fwd+bwd + FAST + fused，PR #17 配置）
的 quality-v1 9/9 有明确配置映射；本轮新 `all_bwd`（native fwd + fixed bwd +
fused + FAST，当前树 `a6ee9d70…`）更换了 GELU 前向和训练脚本版本，**质量状态
为 PENDING，不能沿用旧 9/9**。若按任务质量验收，需用 `all_bwd` 补 42/43/44
三 seed 的 quality-v1，并与本轮性能指向同一配置。

**按配置的质量/任务状态**：

| 配置 | quality-v1 | 3 卡/任务结果 |
|---|---|---|
| 旧 `all_fixed`（fixed GELU fwd+bwd + FAST + fused） | **9/9 PASS**（PR #17） | **3 卡 6/3/2 final 5/5** |
| 新 `all_bwd`（native fwd + fixed bwd + fused + FAST） | **PENDING（未跑）** | **PENDING（未跑）** |

**单卡三轮稳态**（原始 `train_retrieval.py` 入口，卡 3，600 samples/rank，
eval/test 256，窗口 optimizer steps 6–15；同批 native 与候选）：

| 配置 | runs | median (ms) | 时间 vs native | 整窗口吞吐 vs native |
|---|---:|---:|---:|---:|
| native（本次） | 3 | 2827.2 | — | — |
| `gelu_bwd`（native fwd + fixed bwd，unfused，FAST off） | 3 | 2557.6 | **-9.5%** | **+11.6%** |
| `gelu_bwd + fused`（同 GELU，FAST off；即 `strict_safe` run label） | 3 | 2529.9 | **-10.5%** | **+15.5%** |
| `all_bwd`（同 GELU，fused，FAST on） | 3 | 2491.1 | **-11.9%** | **+16.2%** |
| `strict_native`（全 native GELU，fused，FAST off） | 3 | 2790.2 | **-1.3%** | **+5.3%** |

按 median 计算每步节省：`all_bwd` **336.1 ms/step**、`gelu_bwd + fused`
**297.3 ms/step**、`gelu_bwd` **269.6 ms/step**、全 native + fused
**37.0 ms/step**。

- `all_bwd`（仅把 final 的 fixed forward 换成 native forward）仍有 **-11.9%**
  时间 / **+16.2%** 吞吐，说明固定 GELU forward 只贡献约 1 个百分点；`gelu_bwd`
  与 `strict_safe` 的差值（约 1–2%）是 fused/FAST 的贡献。
- native 本次 r2/r3 各有一个 ~4.7 s outlier（p95 4694.5 ms）；整窗口吞吐会被
  native 的 p95 拉低，**时间列的中位数（median-of-run-medians）是更稳健的口径**。
  候选 run 的 p95 为 2648–3016 ms，没有同类 outlier。
- 全 native GELU + fused + FAST off 只有 **-1.3%** 时间 / **+5.3%** 吞吐（整窗口
  受 native 单次 p95 4694.5 ms outlier 影响；median-of-medians 只 -1.3%）。
- 性能前沿：fixed fwd+bwd+FAST **-12.9%**（strict FAIL）→ fixed bwd+FAST
  **-11.9%**（strict FAIL）→ fixed bwd+FAST off **-10.5%**（strict FAIL）→
  fully native+fused+FAST off **-1.3%**（**strict 也 FAIL**，见上表）。
  因此 **已测加速候选均未通过严格 300 步**；唯一 PASS 是全 native、unfused、FAST off
  的基线。最终 3 卡 6/3/2 的 5/5 结论不变；任务级验收仍以 quality-v1 和
  train/val/test 为准。


#### 4.2.2 数据准备候选：tokenization 预取（2026-12-11，REJECTED）

从全 native GELU、unfused AdamW、FAST off 的严格安全基线出发，试了第一个非数值
候选：一 batch 提前的 tokenization 线程 + 按文本 tuple 精确缓存。

- 改动：`train_retrieval.py` 加 `FLAGSCALE_TOKEN_PREFETCH`（默认 0）；在
  `nxt = next(stream)` 后启动后台线程 tokenize 下一 micro-batch 的 5 个字段，
  主线程按同一 text tuple 命中缓存。缓存只复用 tokenizer 输出，不改变 batch
  顺序、token、mask 或模型调用。补丁 `scripts/token_prefetch.patch`；源码哈希
  `bdb5e91d…`（相对 `a6ee9d70…` 只加默认关闭的 prefetch 代码，native/off 的
  步时与旧树一致）。
- 成本探针（`scripts/probe_tokenization_cost.py`）：60 个 micro-batch 的
  tokenization 共 1.652 s，**27.53 ms/micro-batch、110.14 ms/optimizer step
  (accum4)**；首个 epoch 的 300 个 text tuple 全部唯一，缓存只在跨 epoch 命中，
  本次测的是线程重叠。
- A/B（健康卡 4，同初态/输入，2 对独立运行，窗口 steps 6–15）：

| 运行 | off median (ms) | on median (ms) | Δ |
|---|---:|---:|---:|
| pair 1 | 2820.3 | 2977.3 | **+157.0 ms（+5.57%）** |
| pair 2 | 2849.0 | 2999.0 | **+150.0 ms（+5.26%）** |

- 四次运行的 15 个 step 中，`window_loss` 在日志保留的**六位小数**上相同、
  学习率相同（例如 step15 都是 0.826209 / lr 1.6e-6）。**完整梯度、更新后
  参数、token/mask 指纹尚无直接对照**，不能据此扩大为“精度完全保持”。
- 20 个配对步骤全部变慢（两对 p50 +5.57% / +5.26%），当前结果能确认这个
  实现退化；**整步是否受 CPU 限制仍需时间线或锁等待数据验证**，不能仅凭
  总耗时归因。
- 实现限制：主线程处理当前批次前已启动下一批线程，两者共用 tokenizer 锁，
  后续批次可能抢先占锁；全局字典也会持续保留文本和张量。该补丁已归档为
  rejected；若继续探索数据准备，应改用独立 worker + 有界队列，消费后释放，
  分别记录主线程等待、预取命中和内存峰值，核对顺序/token/mask 并计入预处理
  成本。

#### 4.2.3 布局 trace 与当前阻塞（2026-12-15）

- 已回退 `train_retrieval.py` 的 prefetch 代码，基线恢复为 `a6ee9d70…`。
- `probe_layout_ops.py` 对单个 micro-batch 前反向做 TorchDispatch 级 trace，
  过滤 transpose/to_copy/copy/clone/contiguous：
  - 前向 `_to_copy` 的高频位点是 `F.layer_norm`（`(1024,)` bf16 weight/bias
    每次 LayerNorm 都转 float32，约 490 次/micro-batch，含反向）和
    `torch_xmlir/nn/linear.py:244/167/114`（5 个字段的 `(10,L,1024)` 输入在
    linear 内做 dtype 转换，每个形状 96 次）。
  - `modeling_xlm_roberta.py:314/340/345/373` 的 24 层 attention transpose 是
    **bf16 view**，不产生 82.4 ms 的 float16 transpose kernel。
  - profile 中的大项是 vendor `torch_xmlir` linear/attention 内部的 fp16/bf16
    布局转换：`transpose_021_sdnn_bsp<float16>` 82.4 ms / 1936 calls、
    `cast_te` 56.2 ms / 4800、`cluster_cast_kl3<bfloat16,float>` 41.4 ms /
    6610、`<float,bfloat16>` 41.0 ms / 5789、`transpose_0213_cluster<float16>`
    27.9 ms / 2880、`broadcast_mtn_kl3` 19.5 ms / 2120。
- 改进后的 `probe_layout_reuse.py` 增加 module/phase、输入/输出对象 `id`、
  offset、version、shape/stride/dtype/device 和目标 dtype，完整记录在
  `records.jsonl`：
  - query/key/value 收到**同一个 float32 输入对象/version**，目标 dtype 都是
    bf16；改进分组得到 **120 个 attention call、每个 call 的 Q/K/V 3 次转换
    共享同一 source_seq/version**；同一 LayerNorm 参数对象每个 micro-batch 被
    bf16→fp32 转 **5 次**（5 个字段各一次）。
  - 之前用 `id+version` 出现的 5 组同 id 不同形状是对象生命周期复用造成的误判；
    现在用 weakref `ref() is t` 重新分配 source_seq，并按 attention_call+同层
    Q/K/V 分组，误判已消除。
  - 本次 trace 的前向记录里 storage=0（可能是 dispatch/meta 路径）；普通 XPU
    bf16 张量测试的 storage/data_ptr 为非零（`x=275446235136`），所以 0 不是
    所有 XPU 张量的通例。本报告因此只用同一进程生命周期内的 `id(t)`+`_version`
    判断复用，完整 GPU 关联仍待厂商工具。
- **Q/K/V 预转 cast 候选**（`step0_run.py --qkv-cast-mode shared|independent`）：
  - **independent**：Q/K/V 各自把 float32 输入预转为 bf16 后调用原 linear；
    step0 loss **1.254700 vs 1.257288（rel 0.206%）**、logits
    **0.262–0.330%（micro1 0.261843%）**、完整梯度向量 **46.39%**、参数增量
    **53.43%**。
  - **shared**：每层只转一次、三路共用；loss/logits 与 independent **完全相同**，
    完整梯度 **46.59%**、参数增量 **53.51%**。
  - 实际命中：24 层全命中；4 micro-batch × 5 字段 × 24 层 × 3 投影 =
    **1440 次**（shared 的 `shared_hits=1440` / independent 的
    `independent_casts=1440`），记录在 `shared_qkv_v3.json` /
    `independent_qkv_v3.json` 的 `qkv_cast` 字段。
  - **单层探针**（layer0 attention，anchor `[10,12,1024]`，固定真实输入/
    权重/三路上游梯度/RNG；`probe_qkv_layer.py`）：
    - native replay 与模型现场捕获的 Q/K/V **完全一致**（rel 0）。
    - native vs independent：q/k/v rel **2.16e-5 / 3.57e-5 / 2.06e-5**；
      输入梯度 **0.239%**；三个权重梯度 7.3e-6 / 1.4e-5 / 8.9e-6。
    - native vs shared：q/k/v 同一差异；输入梯度 **2.03e-6**；权重梯度相同。
    - independent vs shared：q/k/v **完全相同（rel 0）**、权重梯度相同；
      只有输入梯度差 **0.239%**。
  - **单层 kernel 对照**（layer0 / shape `[10,492,1024]`，torch.profiler
    CPU+CUDA，`profile_qkv_layer_kernels.py`）：

| 变体 | calls | device us | transpose_021 | 真 cast（`cast_te`/`cluster_cast`） | broadcast |
|---|---:|---:|---:|---:|---:|
| native（fwd+bwd） | 23 | 1126.7 | 3 次 110.5 us | 2 次 39.4 us | 3 次 24.7 us |
| independent 预转（fwd+bwd） | 63 | 1096.3 | 0 | 27 次 342.8 us | 0 |
| shared 预转（fwd+bwd） | 59 | 989.5 | 0 | 23 次 258.5 us | 0 |

  - **阶段定位**：native forward 11 calls/378.3 us，`transpose_021` **0 次**、
    cast 1 次 20.9 us、broadcast 3 次 25.1 us；native fwd+bwd 23 calls/1126.7 us，
    `transpose_021` **3 次 110.5 us**；independent/shared fwd+bwd 均 **0 次**
    该 transpose。单独 forward 的 layer0 `qkv/attn_out/ffn` linear 分组也均为
    0 次。因此该 FP16 transpose 在 **native linear 的 backward** 路径，不是
    forward。单层 profile 每种模式仅采一次（不同采样总时间差 <0.7%），仅用于
    路径识别，不作为稳定加速结论。
  - **cast/broadcast 分开统计**：`summarize_linear_groups.py` 从归档 rows 离线
    重算六组 forward linear，真 cast 合计 **161.1 us**、broadcast 合计
    **59.4 us**（此前 `"cast" in name` 误把 broadcast 计入，220.5 us 已修正）。
    例：query cast 20.8 us + broadcast 8.3 us；FFN intermediate cast 20.6 us +
    broadcast 34.0 us。`test_linear_groups_summary.py` 覆盖 `cast_te`、
    `cluster_cast` 与 broadcast。
  **Q/K/V 是整步 82.44 ms `transpose_021_sdnn_bsp<float16>`（1936 次）的
  已验证来源之一**：单层长序列 native backward 命中 3 次，按 4 micro-batch ×
  5 字段 × 24 层 × 3 次外推为 1440 次（**74.4%**），仍剩 **496 次**未逐调用
  归属（可能来自 attention output、FFN 等其他 Linear），且不同长度的单次
  耗时不同，**整步可节省部分仍待测**。
  - 结论：前向分叉的主因是**把 Linear 输入从 float32 预转成 bf16**（vendor
    linear 按输入 dtype 选择路径），不是共享转换节点；shared 只在反向输入
    梯度汇合顺序/精度上带来约 0.2 个百分点差异。该预转实现 **REJECTED**。
    这**不排除**在保留原始 float32 输入语义的前提下复用 vendor 内部转换；
    后者需要 torch_xmlir 接口和单独实验。
- **反向分支拆分（2026-12-15）**（`probe_qkv_backward_branches.py`）：固定 query
  的真实输入/权重/上游梯度，profile 仅反向，分别只求 dX、只求 dW、同时求两者
  （长/短两种已捕获长度）：

| shape | 分支 | device us | calls | transpose_021 | 真 cast | 梯度范数 |
|---|---|---:|---:|---:|---:|---|
| `[10,12,1024]` | dX | 15.8 | 2 | 0 | 1 次 2.4 us | 0.017089 |
| | dW | 17.4 | 2 | 1 次 7.0 us | 0 | 0.387685 |
| | both | 32.9 | 4 | 1 次 7.0 us | 1 次 2.4 us | 0.017089, 0.387685 |
| `[10,492,1024]` | dX | 104.3 | 2 | **0** | 1 次 18.4 us | 0.005042 |
| | dW | 146.1 | 2 | **1 次 37.2 us** | 0 | 0.132497 |
| | both | 250.2 | 4 | 1 次 37.3 us | 1 次 18.4 us | 0.005042, 0.132497 |

  - **梯度直接比较（profiler 窗口外）**：短/长两种 shape 下，dX-only vs
    both.dX、dW-only vs both.dW 均 shape/dtype 一致、`finite=True`、
    **`equal_frac=1.0`、`max_abs=0`、`rel_l2=0`**（逐元素完全相同）。
  - 结论范围：仅**layer0 query**、已捕获长度 **12/492**；dX 无该转置，dW 和
    both 各有 1 次。长序列 dW 的 37.2 us 占该次 dW 146.1 us 的 **25.5%**，
    整步潜在收益仍未实测。`hydra_linear` 没有暴露 dW GEMM 的 transpose/布局
    参数；最小复现的输入/权重/上游梯度指纹及逻辑 M/N/K 记录在
    `backward_branches.json`（h12 `cac4ff51…`、gq12 `d4f53516…`、w
    `5c5e38fc…`、h492 `ff377e34…`、gq492 `8192f119…`；dX M/N/K 120/1024/1024
    与 4920/1024/1024，dW 1024/1024/120 与 1024/1024/4920；实际设备布局未知）。
- 1D LayerNorm weight/bias 的重复 cast 只有 1024 元素；缓存它需要自定义 autograd
  并会改变参数梯度。41 ms 的 `<float,bfloat16>` 类别主要由大激活 cast 贡献，
  不是这 1D 参数。retrieval wrapper 中没有发现可安全删除的 Python 级重复
  cast/transpose/copy。
- **Linear clone/copy 审计**：归档 9078 条记录中，前向 clone/copy 共 360 条，
  全部位于 `attention.output.dense`（24 层 × 5 字段 × 3 次：bf16 clone、fp16
  clone、fp16 copy_），是 vendor linear 内部布局转换（stride 如
  `[12288,64,1024,1]` → `[12288,768,64,1]`），不是 wrapper 可安全删除的重复
  物化。

  ```bash
  # 单层 Q/K/V 最小复现（初态 -> 数值对照 -> kernel profile）
  python3 scripts/step0_prepare.py --out /tmp/step0/initial.pt --tree /workspace/FlagScale
  python3 scripts/probe_qkv_layer.py --initial /tmp/step0/initial.pt \
    --tree /workspace/FlagScale --out /tmp/qkv_layer/summary.json
  XPU_ENABLE_PROFILER_TRACING=1 XPU_CUPTI_ENABLE_DEVICE=0 \
    python3 scripts/profile_qkv_layer_kernels.py --initial /tmp/step0/initial.pt \
    --tree /workspace/FlagScale --out /tmp/qkv_layer/kernels.json
  XPU_ENABLE_PROFILER_TRACING=1 XPU_CUPTI_ENABLE_DEVICE=0 \
    python3 scripts/probe_qkv_backward_branches.py --initial /tmp/step0/initial.pt \
    --tree /workspace/FlagScale --out /tmp/qkv_layer/backward.json
  # 离线重建/校验布局记录
  python3 scripts/summarize_layout_reuse.py \
    --records results/layout-trace-2026-12-15/records.jsonl --out /tmp/reuse-summary.json
  python3 scripts/test_layout_reuse_summary.py
  python3 scripts/test_linear_groups_summary.py
  ```

  期望输出：`native_replay_vs_captured` q/k/v rel 0；`independent_vs_shared`
  q/k/v rel 0、input_grad 约 0.239%；native vs independent q/k/v rel
  2.16e-5/3.57e-5/2.06e-5；kernel 表见上（单次采样有 <1% 波动）；反向分支
  dX 无 transpose、dW 1 次 transpose、both 与分开梯度一致；离线校验
  `records=9078`、120 组 Q/K/V、cast 161.1 us/broadcast 59.4 us。
  **离线测试需要 PyTorch**；已用非默认树 `/workspace/FlagScale-stock` 和全新
  输出目录 `/tmp/opencode/clean-repro/deep/` 验证 `step0_prepare.py`、
  `probe_qkv_layer.py`、`profile_qkv_layer_kernels.py`、`probe_layout_reuse.py`
  均可启动并给出相同单层数值（kernel 单次采样略有波动）；`step0_prepare.py`
  记录绝对 `tree/config/flagscale_file` 并自动创建输出父目录。
  `probe_metadata.json` 保留采集版本：脚本 `f05397ac…` / commit `3b955cf3`，
  records `7acd0591…`；当前脚本 `0ca91c62…` / commit `101fc4fa` 的干净树复测
  单列在 `repro_clean_test.json`。
- 平台不提供 CUPTI 关联事件，本报告不把 490 次 CPU 调用强行配成 490 个 device
  kernel；设备时间来自 `profile-card5/native.json` 的 kernel 聚合，CPU→device
  的逐调用对应仍待厂商工具。单点开关（Q/K/V 共享 cast）已验证该复用点会改变
  step0 数值，因此无需再做该点的整步 kernel 计数。
- 证据：`probe_layout_ops.py`、`probe_layout_reuse.py`、
  `logs/layout-trace-2026-12-15/layout-trace.log`、`layout-reuse.log`、
  `records.jsonl`、`results/layout-trace-2026-12-15/summary.json`、
  `results/layout-trace-2026-12-15/qkv_shared_cast.json`。
- **当前待解阻（需厂商支持）**：最小复现为 `probe_layout_reuse.py` 的单层
  Q/K/V（float32 hidden_states `[10,L,1024]`，bf16 Q/K/V 权重，三个 projection
  共享同一输入对象/version），以及 `results/profile-card5/native.json`。
  需要 torch_xmlir 提供以下任一接口：
  1. **fused QKV linear**：保留 float32 输入语义，内部只做一次
     cast/layout/transpose，完成三路 GEMM；
  2. **可复用的 preconvert handle**：允许把同一 float32 输入转换到 vendor
     layout 后，供 Q/K/V 三个权重复用；
  3. **transpose-free dW GEMM**：在保持 float32 输入/累加语义和梯度的前提下
     提供 dW 分支的转置参数/布局，或 fused QKV 反向接口。
  回归方法：同一单层 Q/K/V 的 forward 输出、输入梯度、三个权重梯度与 native
  一致；再做固定 step0 的 logits/完整梯度/参数增量，最后按 seed42→43/44 的
  300 步与同配置三轮稳态验收。当前最佳加速配置仍为 `all_bwd`
  （-11.9%/+16.2%/336.1 ms/step，strict FAIL）和旧 `all_fixed`
  （-12.9%/+11.8%，quality 9/9 + 3 卡 5/5）。


#### 4.2.4 独立分词 worker 候选（2026-12-15/16，INCONCLUSIVE / 平台阻塞）

在 baseline `a6ee9d70…` 上实现独立分词 **worker 进程**（`spawn`）+ 有界输入/输出
队列：worker 独占 tokenizer，主线程只投递下一 micro-batch 的 5 个字段文本并按
text tuple 取回 CPU tensor；`FLAGSCALE_TOKEN_WORKER=1`，patch
`scripts/token_worker.patch`（已从工作树回退，基线仍为 `a6ee9d70…`）。这是对
此前共享 tokenizer 线程方案（已 REJECTED）的独立进程版本。

- **唯一有效配对**（卡 4，先 off 后 on，窗口 steps 6–15）：
  - off median **3161.3 ms**；on median **2826.25 ms**（-335.1 ms / -10.6%）；
  - 15 步 `window_loss` 六位小数与 lr 完全一致；
  - 但 off 比健康历史 native **2820 ms** 慢 12%，on 恰好接近 2820 ms，因此这
    一对的“收益”无法与平台负载区分，**不能作为加速结论**。
- **后续配对失败/失效**：
  - 卡 4 第 2/3 对：off 4762.8 / 4930.1 ms，on 5092.6 / 4980.5 ms（平台负载，
    两边同慢）；
  - 卡 5：off 在 model load 报 299；on 超时；
  - 卡 2/7/0：model load 超时；卡 3/4 出现 11 GB phantom 占用与 33–100% util；
  - 多个 card 上的 `train_retrieval` 进程在 model load 挂起，已清理。
- 结论：**INCONCLUSIVE / 不接收**。第一对 on 更快但同期 off 基线异常，且无法
  获得第二对干净交替 A/B；需要在健康卡静默窗口重放 off/on 两对（可重新应用
  `scripts/token_worker.patch`）。平台阻塞的最小复现：`run_trainer_entry.sh`
  `FLAGSCALE_TOKEN_WORKER=0/1` 在 model load 阶段 299 或挂起；需要可用的健康
  P800 卡窗口。


#### 4.2.5 严格安全主机调度候选（2026-12-16/17，最终源码；隔离复测满足单卡验收判据）

在不改变任何模型/算子数值路径的前提下，在 baseline `a6ee9d70…` 上加入三个
环境开关（off=`0` / on=`1`，同一源码树可切换；`FLAGSCALE_STRICT_STATS=1`
只用于精度/短测诊断，性能 A/B 关闭）：

- `FLAGSCALE_PINNED_H2D=1`（`flagscale/train/losses/retrieval.py`）：
  `move_features` 先对 CPU 输入 `pin_memory()`，再用
  `to(device, non_blocking=True)` 异步 H2D；每个字段的拷贝在当前 stream 记录
  `torch.cuda.Event`，pinned 源张量放入 keepalive 队列，在下一次
  `move_features` 调用时按 `event.query()` 释放拷贝已完成的条目（FIFO），
  另设 4096 entry 安全上限并计数 forced_eviction。严格运行中 315,196,320 B
  拷贝分 12,000 次完成、6000 个 event 全部按完成释放、forced_eviction=0、
  keepalive 峰值 4 entry / 163,840 B（当前 0）。
- `FLAGSCALE_FAST_ATTN_MASK=1`（`flagscale/models/retrieval/transformer_encoder.py`
  + `losses/retrieval.py`）：在 CPU 端计算 attention_mask all-ones 标记，经
  H2D 张量属性 `_flagscale_mask_all_ones` 传入（不改变 tokenizer `features`
  keys，输入指纹不变）。forward 首次遇到带标记输入时调用
  `_install_fast_attn_mask()` **一次性安装进程级包装并保持到进程结束**（不是
  临时替换），替换
  `transformers.models.xlm_roberta.modeling_xlm_roberta._prepare_4d_attention_mask_for_sdpa`：
  all-ones 返回 `None`，否则调用同一个
  `AttentionMaskConverter._expand_mask(mask, dtype, tgt_len)`；无标记输入回退
  原函数；异常时 `finally` 清空 `_PENDING_MASK_ALL_ONES`。当前验证范围限于
  **单线程**进程。严格运行 6000 次 forward：all-ones 82、有 padding 5918、
  回退 0，结束时 pending flag 为 None。
- `FLAGSCALE_DEFER_LOSS_SYNC=1`（`flagscale/train/train_retrieval.py`）：
  `train_epoch` 与严格/短测 runner 共用 `LossWindow`/`check_loss_values`：
  window 内只保存 `raw_loss.detach()`，窗口末一次性 `torch.stack(...).cpu().tolist()`
  并做 finite 校验；直接保留每次 `train_epoch` 同一窗口处理函数。严格 300 步
  ×300 seed 组（1200 micro-batch ×3 seeds）均记录 adds=1200、flushes=**300**、
  values=1200；关闭对照组（`off` 300 步）flushes=**0**（见本节 off 对照）。

补丁：`results/strict-safe-host-2026-12-16/scripts/strict_safe_host_candidate.patch`
（分文件 `defer_sync_only.patch`、`fast_attn_mask.patch`、`pinned_h2d.patch`）。
候选源文件 SHA256：`train_retrieval.py` `734b7922…`、`transformer_encoder.py`
`0556f895…`、`losses/retrieval.py` `36a5e687…`（baseline
`a6ee9d70…`/`88a7b1bc…`/`cd84e26f…`）。严格 runner 记录实际加载模块哈希，
三个 seed 进程均 `loaded_matches_tree=True`；短测 `MAX_SAMPLES=80/100` 加载哈希同样一致。

**固定 initial step0 数值**（`step0_run.py`，初始 `initial.pt`，input
fingerprint `e35c08498bd855bb`，unfused、FAST off）：4 个 micro-batch logits
全部 `torch.equal=True`；完整梯度 389/389 张量逐元素相等（`max_abs=0`,
`rel_l2=0`）；一步参数增量 391/391 张量逐元素相等（`max_abs=0`, `rel_l2=0`，
`step0/compare.json`）。

**短测（先于长测）**：
- 共享 `LossWindow`/`train_epoch` 窗口短测（`short/windows.json`）：
  `normal_8`（8 micro=两个完整窗口）off/on loss/update=2/参数完全一致；
  `normal_10`（10 micro=2 个完整窗口+2 micro 尾窗口）off/on
  loss/update=3/参数完全一致；首个 micro 注入 NaN/Inf（off 与 defer）均在
  `optimizer.step()` 前中止（updates=0）；尾部 micro 注入 NaN/Inf 均在前两个
  窗口更新后、尾窗口更新前中止（updates=2，未执行第 3 次 optimizer.step）。
- 真实原始入口短跑（`MAX_SAMPLES=80`/`100`，off/on）：
  `model.safetensors` SHA256 完全相同（`21eea908…`/`52960030…`）、`metrics.json`
  相同、输入指纹 steps 相同、15 行 loss/update 日志（忽略 elapsed）相同；
  off/on `switch_snapshot` 分别为全 False/全 True，`loaded_module_files` 与
  `source_sha256` 一致（`short/short_compare.json`）。
- mask 交替/异常短测（`short/masks.json`）：all-ones 与 padding 两类输入
  各交替 2 轮，fast 路径与无标记回退路径输出逐元素相等；异常注入
  `pending_after_exception=None` 且恢复输出相等；forward_calls=11、
  all_ones=2、padding=4、fallback=5、wrapper_installed=True；pinned
  h2d_copies=12、event_releases=6（12 张量）、keepalive peak=2 entry/896 B。
- 离线负例回归（`scripts/test_trajectory_compare_counterexamples.py`，
  `short/test_trajectory_compare_counterexamples.log`，exit=0）：正常合成
  checkpoint PASS/0（有效检查数由 payload 推导，非硬编码 BGE 389/391/1167）；
  final param NaN、candidate final grads NaN、candidate `grads[0]` 标量 NaN（类型错误）、
  optimizer_state `exp_avg` Inf、`exp_avg` None（保留 key）、三类
  `*_tensors_checked` 全 0（diagnostics 仍 true）、step5 `grad_nonfinite=1`、
  diagnostics 缺测、`optimizer_state_nonfinite` 缺测、缺 step、reference final
  grads NaN、reference optimizer_state exp_avg NaN 均 FAIL/非零并断言具体失败
  原因；三种子 seed43 注入 `grad_nonfinite=1` 后汇总 exit=1、overall FAIL、
  seed43 FAIL。比较器同时按候选/参考双侧验证最终 grads 与 optimizer_state 的
  Tensor 类型、shape、有限性和参与集合，必须声明 no-grad pooler 集合；
  `compare_three_seeds.py` 改用 `tempfile` staging，各 seed compare JSON 持久化
  在 `--out` 旁，不依赖 `/tmp/opencode` 写权限。

**严格 300 步（最终源码）**：`scripts/strict_trajectory_fast.py` 与
`train_epoch` 共用 `LossWindow`/`check_loss_values`；逐 micro-batch 输入指纹、
每步 loss（记录精度 6 位小数；同时保存未舍入 `*_raw`）、实际设备端检查：
梯度裁剪前检查 grad、`optimizer.step()` 后检查 params 与 AdamW state
（exp_avg/exp_avg_sq/step），无梯度参数 pooler weight/bias 按预期集合排除；
最终 `final.pt` 保存/校验 grads 与 optimizer_state。三个 seed 0..299 每步
`grad_nonfinite=params_nonfinite=optimizer_state_nonfinite=0`、diagnostics 全
true、`first_anomaly=None`；检查数每步 389 grads/391 params/1167 optimizer
state；比较器额外验证最终 checkpoint grads 389/skip2、state 1167 项全 finite、
无缺少/额外 key；三 seed 验证 `verdict=PASS`、comparator rc=0。

| seed | input fp | initial | final param sha16 | loss max rel | param l2_rel max | max_abs | diagnostics | verdict |
|---:|---|---|---|---:|---:|---:|---|---|
| 42 | `3b1d68c2…` | `74fb309b…` | `9ed5ce3c…` | 0 | 0 | 0 | 300/300 步全查 | **PASS** |
| 43 | `3b1d68c2…` | `74fb309b…` | `94569961…` | 0 | 0 | 0 | 300/300 步全查 | **PASS** |
| 44 | `3b1d68c2…` | `74fb309b…` | `7624ffcf…` | 0 | 0 | 0 | 300/300 步全查 | **PASS** |
| off 对照 42 | `3b1d68c2…` | `74fb309b…` | `9ed5ce3c…` | 0 | 0 | 0 | 300/300 步全查 | **PASS** |

off 对照（seed42，三开关全 0 + `FLAGSCALE_STRICT_STATS=1`）：defer
adds=1200、flushes=**0**，pinned H2D copies/bytes/event_releases=0，mask
forward_calls/all_ones/padding/fallback=0，每步诊断仍实际检查 389 grads/
391 params/1167 state（全 0），loss 与 final param sha16 `9ed5ce3c…` 与 native
逐项一致，comparator PASS（`control_s42/{summary,compare}.json`）。

严格运行记录：调度开关解析全 True、1200 micro-batch/每 seed、defer flushes
300、pinned H2D copies 12,000/bytes 315,196,320、event releases 6000 events/
12,000 tensors、forced_evictions=0、keepalive peak 4 entries/163,840 B、mask
all_ones 82/padding 5918/fallback 0；host RSS peak 4,638,388–4,656,000 KB
（约 4.4 GiB），device memory peak 26.822 GB（`strict_s42/43/44/summary.json`）。
`three_seed_compare.json` 汇总 3/3 PASS；每步 raw/6dp loss、final 391 张量
逐元素与 native 相同。

**quality-v1 / train-val-test**：新三 seed `final.pt` 的 checkpoint digest
（`numerics_retrieval_eval.py` 的 `digest_params`）逐 seed 与已评估的 300 步
quality-v1 final 相同（`79e39257…`/`e2f9439f…`/`a5c60f38…`），评测代码
`numerics_retrieval_eval.py`/配置/数据未变，按规则**绑定已有 quality-v1 记录**
（`quality/quality_binding.json`）：三 seed 相对 native 的
MRR/nDCG@10/Recall@1/Recall@10 delta 全 0.0，`quality_verdict_strict_safe_host.json`
3/3 PASS、overall PASS。原始入口 15-step 运行完整 train/validation/test，
`train_loss=0.819236`, `validation_loss=2.028826`, `test_loss=2.067236`，
与 off/native 相同。

**隔离窗口固定三对复测（2026-12-17 v4，主性能口径，满足单卡验收判据）**：
`results/strict-safe-host-2026-12-17/long_ab_v4_isolated/{isolated_retest_plan.json,summary.json,slow_step_analysis.json}`。
计划在看结果前固定并沿用原计划（原 `long_ab_plan.json` 保留，勘误
`long_ab_plan_errata.json`：`expected_micro_batches=2200` 是单位笔误，实际
2200 samples / 220 micro-batch / 55 updates / 40 samples per step）：卡 3、原入口、
candidate v2 源哈希 `734b7922…`/`0556f895…`/`36a5e687…`、batch 10/accum 4/seed 42、
`MAX_SAMPLES=2200`/`EVAL_MAX_SAMPLES=256`、strict_stats=0、三对顺序
on→off、off→on、on→off、每 run 5 预热+50 计时步，保留全部有效步。隔离条件与同期
上下文（`isolated_context_summary.json`、每 run `context_before/after.json`）：
watcher 值守进程已 defunct，02:10–02:45 UTC 窗口内 watcher 日志 0 条事件
（`watcher_events_excerpt.jsonl` 为空）；六 run 前后卡 3 均 4MiB/0% 空闲；02:13 UTC
曾观察到一个残留 `timeout 60 python3 gate_op.py`（卡7，占 1/384 host core），02:37
已消失，已记录。

**进程内证据**（`runs/<name>/inproc_evidence.json`，训练进程运行时 wrapper
`train_with_inproc_evidence.py`，不改候选源码/张量/优化器）：
六 run 全部 rc=0 / 55 optimizer steps / 220 micro-batch；每 run 220 条实际 raw
batch digest、1100 条实际 CPU tokenized feature digest（每 step 4 raw / 20 feature），
六 run 逐 step 指纹完全一致（`all_steps_sha16=04de3876…`）；六 run 实际 loaded module
paths/SHA256 与源码一致（`loaded_matches=True`）；实际解析开关（off 全 False / on
全 True，strict_stats=False）与 raw env 一致；`summary.json` 校验
`plan_required_fields_and_schedule`、步数、输入、开关、source/loaded、loss/lr、
metrics、`--require-inproc` 全部为 True。另保留训练后独立进程重建/解析的
`input-fingerprint.json`、`run_env.json` 作对照（口径为“同配置重建输入一致、
同环境解析路径与文件哈希一致”，非训练进程内记录）。主机 RSS peak
4,369,036–4,959,996 KB；xpu-smi 设备已用峰值 27,106 MiB（26.47 GiB / 28.42 GB，
~2s 采样）全部 run；与 300-step 精度组 26.822 GB allocator 口径分开。

| pair | 顺序 | off median / P50 / P95 / max / sum / sps | on median / P50 / P95 / max / sum / sps | paired diff median | on 更快步 | 窗口 sum Δ | full-flow wall off→on (s) |
|---|---|---|---:|---:|---|---:|---:|
| pair1 | on→off | 2736.31 / 2736.31 / 3134.4 / 3225.4 / 137359.6 / 14.560 | 2681.60 / 2681.60 / 3075.2 / 3184.1 / 134744.9 / 14.843 | −49.60 ms | 50/50 | **−2614.7 ms (−1.90%)** | 191.697→188.167 |
| pair2 | off→on | 2720.99 / 2720.99 / 3188.4 / 4136.8 / 138741.8 / 14.415 | 2682.00 / 2682.00 / 3085.8 / 3187.1 / 135244.0 / 14.788 | −43.15 ms | 50/50 | **−3497.8 ms (−2.52%)** | 194.080→187.613 |
| pair3 | on→off | 2717.17 / 2717.17 / 3123.3 / 3223.3 / 136871.8 / 14.612 | 2682.50 / 2682.50 / 3077.0 / 3193.7 / 134938.7 / 14.822 | −38.45 ms | 50/50 | **−1933.1 ms (−1.41%)** | 190.355→186.689 |

三对合计（150 配对步全部有效、无剔除）：off **412973.2 ms** → on **404927.6 ms**
（**−8045.6 ms / −1.95%**）；整窗口吞吐 **14.529 → 14.817 samples/s（+1.99%）**；
paired step diff median **−43.6 ms**；**150/150** 配对步 on 更快；P50
2733.75→2682.5 ms、P95 3146.6→3077.0 ms、max 4136.8→3193.7 ms；3-run
median-of-run-medians 2720.99→2682.0 ms（−1.43%）；off 三窗口 sum
137359.6 / 138741.8 / 136871.8 ms，波动范围 1870.0 ms（中位数 1.36%），合计收益
1.95% 大于同期 off 波动；on 三窗口 range 499.1 ms（0.37%）。全流程 wall
（含启动/验证/测试/保存，排除 metadata fingerprint ~9.4 s）median
191.697→187.613 s（−2.13%）。慢步：唯一 >3300 ms 步为 off pair2 optimizer_step 22
的 4136.8 ms（无 watcher 事件重叠；`v4/slow_step_analysis.json`），on 无 >3300 ms
步（最大 3193.7 ms），无反复候选特有慢步。结论：精度/质量通过，三对各自窗口和
合计均改善、收益超过同期 off 波动、无候选特有慢步，**满足单卡阶段验收判据，申请
owner 阶段复审/归档**；PR 保持 draft/open，Issue #9 保持 open，开关默认仍为 0，
`deployable=false`、`hardware_status=unverified`，多卡另行跟踪。

**首轮长窗口 A/B（2026-12-16 v3，预注册，受外部 watcher 干扰；保留为历史/全部尝试）**：开跑前固定计划
`results/strict-safe-host-2026-12-16/long_ab_v3/long_ab_plan.json`（先于结果）：
同一健康卡 3、同一原始入口/源码（candidate v2 哈希 `734b7922…`/`0556f895…`/
`36a5e687…`）、batch 10、accum 4、1 epoch、seed 42、`MAX_SAMPLES=2200`、
`EVAL_MAX_SAMPLES=256`、strict_stats=0；固定三对独立进程顺序
on→off、off→on、on→off，每 run **5 预热 + 50 计时更新步**（optimizer steps 6–55，
2000 timed samples/run），保留所有步、不做异常剔除。原计划保留不变；勘误
`long_ab_v3/long_ab_plan_errata.json` 说明原计划字段 `expected_micro_batches=2200`
是单位笔误：2200 为 samples，实际 220 micro-batch、55 optimizer updates（40 samples/step），
设计未改。**证据范围**：六次 v3 A/B 的输入一致来自训练结束后独立进程按同配置重建
loader/tokenizer 的 token/mask 指纹（**同配置重建输入一致**）；`run_env.json` 的
路径与 `loaded_module_files` 哈希由独立环境解析进程计算（**同环境解析路径与文件哈希
一致**），不是在训练进程内记录。精度 runner 的进程内证据单列（`strict_trajectory_fast.py`
在同一进程内记录实际加载模块哈希、解析开关和实际消费 micro-batch）。
6 run 全部 `rc=0`、
每 run 55 optimizer steps、每 run 220 micro-batch 且 **55-step token/mask 指纹**
逐 step 哈希一致（`all_steps_sha16=e2fd9e28…`，input fingerprint 文件记录
55×4 micro-batch 全部指纹）、55 步 `window_loss`/lr 全部一致、train/val/test
一致（0.777306 / 2.031771 / 2.071067）、`run_env.json` 开关快照（off 全 False
/ on 全 True，strict_stats=False）和 loaded hashes 与 tree 一致；每 run
`context_before/after.json` 保留设备占用与其他任务快照。主机 RSS 峰值
4,379,152–5,317,032 KB（约 4.18–5.07 GiB）；xpu-smi 设备已用峰值均
**27,106 MiB**（26.47 GiB / 28.42 GB decimal，~2s 外部采样；与 300-step 精度
诊断组的 26.822 GB torch allocator 口径分开）。

| pair | 顺序 | off median / P50 / P95 / max / sum / sps | on median / P50 / P95 / max / sum / sps | paired diff median | on 更快步 | 窗口 sum Δ | full-flow wall off→on (s) |
|---|---|---|---:|---:|---|---:|---:|
| pair1 | on→off | 2746.76 / 2746.76 / 3242.8 / 4042.6 / 139776.2 / 14.309 | 2708.15 / 2708.15 / 3211.6 / 5168.6 / 140356.2 / 14.249 | −30.75 ms | 48/50 | **+580.0 ms (+0.41%)** | 196.396→197.254 |
| pair2 | off→on | 2752.30 / 2752.30 / 3214.5 / 5253.5 / 142028.7 / 14.082 | 2662.64 / 2662.64 / 3174.8 / 4308.7 / 136228.4 / 14.681 | −53.80 ms | 48/50 | **−5800.3 ms (−4.08%)** | 199.030→190.013 |
| pair3 | on→off | 2741.79 / 2741.79 / 4012.6 / 4707.3 / 141824.6 / 14.102 | 2684.62 / 2684.62 / 3180.4 / 5482.3 / 139049.5 / 14.383 | −37.30 ms | 48/50 | **−2775.1 ms (−1.96%)** | 194.782→191.583 |

三对合计（`long_ab_v3/summary.json`，主结果，所有 150 配对步保留）：
off **423629.5 ms** → on **415634.1 ms**（**−7995.4 ms / −1.89%**）；
整窗口吞吐 **14.163 → 14.436 samples/s（+1.92%）**；paired step diff
median **−39.25 ms**；on 更快 **144/150** 步；全部 on/off timed step 的 P50
2746.8→2683.6 ms、P95 3631.1→3180.4 ms、max 5253.5→5482.3 ms；3-run
median-of-run-medians 2746.76→2684.62 ms（−2.26%）；三对 run 窗口 sum 范围：
off 2252.5 ms（1.59% of median）、on 4127.8 ms（2.97%）。全流程 wall
（启动/验证/测试/保存，排除 metadata fingerprint 9.4–9.9 s）median
196.396→191.583 s（−2.45%）。首轮 v3 主口径未满足“三对各自窗口和合计均改善”
（pair1 +0.41%），当时按 #9 条件报告未证实稳定加速；后续隔离窗口 v4 复测见本节
开头（三对与合计均改善）；v3 保留为历史与全部尝试，不替代 v4 主结果。

慢步/归因单列（`long_ab_v3/slow_step_analysis.json`；对齐脚本
`scripts/align_slow_steps.py`；脱敏事件时间片段
`long_ab_v3/watcher_events_excerpt.jsonl`，仅保留时间/卡号/退出码）：14 个
>3300 ms 慢步（on 6 / off 8）中 13 个与 `auto_c2_watch.sh` gate 超时/失败日志
事件在 ±1 s 内重叠；总 22 个事件重叠步中 13 个为慢步：**on 10 重叠步中 6 慢；
off 12 重叠步中 7 慢**，另有 1 个 off 慢步（v3_off_p3 optimizer_step 22，
3756.2 ms）未与记录事件重叠（即 off 总 8 慢）。慢步输入 padding sum 均值
5370.9 vs 正常 5191.9（输入长度相近）。45-step on/off 短 trace
（`long_ab_v3/short_trace_{on,off}_45steps.json`、`short_trace_summary.json`，
真实训练循环仅外部计时包装）：on 慢步 15/40（4238.6/4325.7 ms）分别与 watcher
事件偏移 −0.62/+0.81 s 重叠，阻塞发生在 `move_features→_to_device` H2D
（1779.8/2026.4 ms；fetch 0.88/0.83 ms、flush 0.94/1.02 ms、sync 13.3 ms、
opt 28.4 ms 正常）；off 慢步 6/29（5416.9/3839.0 ms）分别与事件 +1.18/+1.07 s
重叠，阻塞发生在 `window_add` 的每 micro `float(raw_loss)` 同步
（2331.3/1093.3 ms；flush=0、sync 13.3 ms、opt 28.5 ms 正常）。慢步与外部
watcher 事件**高度相关，原因待确认**（缺少隔离对照）；现有证据不指向单一
候选开关，未做开关消融。**仅作单列诊断**（不作主口径，且筛选依赖服务器本地
watcher 日志的脱敏片段）：剔除任一侧与 watcher 事件重叠的配对步后保留 128 个
配对步且 128/128 on 更快（pair1 −1.11%、pair2 −2.05%、pair3 −2.15%，合计
−1.76%）。复测触发：外部 watcher 停止/隔离后按同一预注册计划重跑三对；若三对
各自窗口及合计均改善且无候选特有慢步，再申请阶段验收，避免反复重跑筛选
有利样本。

**先前 15-step 短窗口 A/B（最终源码，修正统计口径；保留作对照）**：
`run_strict_safe_host_ab.sh` 每个进程独立运行；证据范围同上：`run_env.json`
的开关/解析路径/文件哈希来自同环境独立解析进程（**同环境解析路径与文件哈希一致**），
`input-fingerprint.json` 的 step1/step6 token/mask 指纹来自训练后独立进程按同配置
重建 loader/tokenizer（**同配置重建输入一致**，所有 8 次尝试 9 字段/步一致），
不是训练进程内记录；15 步 `window_loss`/lr 全一致。全部 4 对
尝试的计时窗口为 optimizer steps 6–15（每 run 10 步 / 400 samples）：

| attempt | 顺序 | off median / P95 / sum / sps | on median / P95 / max / sum / sps | paired 差中位数 | on 更快步 | 处理 |
|---|---|---|---:|---:|---:|---|
| p1 | on→off | 2813.50 / 3043.1 / 27389.2 / 14.604 | 2844.82 / 4972.0 / 4972.0 / 29572.4 / 13.526 | −45.8 ms | 9/10 | 计入 `all_attempts`；不计入 retained 三对 |
| p1b | on→off | 2797.55 / 3027.2 / 27220.3 / 14.695 | 2765.75 / 3012.3 / 3012.3 / 26919.2 / 14.859 | −28.45 ms | 10/10 | retained |
| p2 | off→on | 2825.85 / 3047.2 / 27415.3 / 14.590 | 2765.10 / 2997.0 / 2997.0 / 26876.2 / 14.883 | −51.15 ms | 10/10 | retained |
| p3 | on→off | 2811.75 / 3039.4 / 27335.4 / 14.633 | 2758.90 / 3000.6 / 3000.6 / 26925.3 / 14.856 | −42.75 ms | 9/10 | retained |

- `paired_step_diff_median_ms`（逐配对步 on−off 的中位数）依次为 −28.45 /
  −51.15 / −42.75 ms（p1 为 −45.8 ms），与“两组 run 中位数之差”
  （on−off median：−31.80 / −60.75 / −52.85 ms）分开列在
  `performance_3run.json`。retained 三对实际 **29/30** 个配对步更快：
  p3 optimizer_step 7 的 on 为 2933.1 ms、off 为 2924.8 ms（慢 8.3 ms）；
  其余慢步无。三对汇总：窗口总时间 80720.7 vs 81971.0 ms（**−1.53%**，
  逐项取整口径；原始时间戳求和 81971.2→80720.8 ms 同为 −1.53%）、
  整窗口吞吐 14.866 vs 14.639 samples/s（**+1.55%**）、3-run
  median-of-run-medians 2765.10 vs 2811.75 ms（**−1.66%**）；含启动/验证/
  测试/保存的旧全流程 wall median 85.722 vs 89.407 s（−4.12%，与稳态窗口
  分开）。
- **全部四对**（无剔除；原始时间戳求和，`performance_3run.json` 的
  `all_attempts`）：off **109360.3 ms** → on **110293.2 ms**（+932.8 ms /
  **+0.85%**），整窗口吞吐 14.631 → 14.507 samples/s（−0.85%）。其中
  p1 on 窗口 optimizer_step 14（窗口计时第 9 步）出现一次 **原因未确认的
  单步延迟 4972.0 ms**（其余 on 步 2353.4–2996.9 ms）；无法从日志归因于
  共享负载，标为“原因未确认”，未做原因断言。原 p1 对（含 v2_off_p1）保留
  在 `all_attempts`，重跑 p1b 对进入 retained；任何剔除后的分析均单独列出，
  不将剔除口径作为唯一结果。
- 日志 `logs/strict-safe-host-2026-12-16/ab-v2/`（含 p1/p1b/2/3），每 run
  元数据 `results/strict-safe-host-2026-12-16/ab/<run>/`；汇总
  `results/strict-safe-host-2026-12-16/performance_3run.json`。更长的
  50-step 固定长窗口见本节开头的最终 A/B 表（主结果）。

**复现/回退命令**（在本报告目录）：
```bash
# 隔离窗口固定三对复测 v4（5 预热 + 50 计时步，训练进程内 evidence）
TRAIN_SCRIPT=/workspace/evidence/train_with_inproc_evidence.py \
  OUTROOT=/workspace/evidence/results-clean/strict-safe-host-ab-v4-isolated-2026-12-17 \
  LOGDIR=/workspace/evidence/logs-clean/strict-safe-host-ab-v4-isolated-2026-12-17 \
  EV=/workspace/evidence MAX_SAMPLES=2200 EVAL_MAX_SAMPLES=256 \
  bash scripts/run_long_ab_v4.sh
# 首轮长窗口固定三对（历史；5 预热 + 50 计时步，MAX_SAMPLES=2200）
EV=/workspace/evidence MAX_SAMPLES=2200 EVAL_MAX_SAMPLES=256 \
  bash scripts/run_long_ab_v3.sh
# on/off 单次原始入口（每个进程生成 run_env.json + input-fingerprint.json）
OUTROOT=/tmp/ab LOGDIR=/tmp/ab_logs EV=/workspace/evidence MAX_SAMPLES=2200 EVAL_MAX_SAMPLES=256 \
  bash scripts/run_strict_safe_host_ab.sh on  on_p1 3
OUTROOT=/tmp/ab LOGDIR=/tmp/ab_logs EV=/workspace/evidence MAX_SAMPLES=2200 EVAL_MAX_SAMPLES=256 \
  bash scripts/run_strict_safe_host_ab.sh off off_p1 3
# 300 步严格/对照（on 或 off）
EV=/workspace/evidence bash scripts/run_strict_safe_host_300.sh on  42 /tmp/strict_s42 strict_safe_host 3
EV=/workspace/evidence bash scripts/run_strict_safe_host_300.sh off 42 /tmp/control_s42 control_native 3
# 验收器/汇总负例、短测与慢步短 trace
python3 scripts/test_trajectory_compare_counterexamples.py
python3 scripts/test_summarize_long_ab_counterexamples.py
python3 scripts/probe_strict_safe_short.py --mode windows
CUDA_VISIBLE_DEVICES=3 FLAGSCALE_FAST_ATTN_MASK=1 FLAGSCALE_PINNED_H2D=1 \
  FLAGSCALE_DEFER_LOSS_SYNC=1 FLAGSCALE_STRICT_STATS=1 \
  python3 scripts/probe_strict_safe_short.py --mode masks
CUDA_VISIBLE_DEVICES=3 XPU_EVENT_KL3_ENABLE=0 OMP_NUM_THREADS=1 FLAGSCALE_STRICT_STATS=1 \
  FLAGSCALE_PINNED_H2D=1 FLAGSCALE_FAST_ATTN_MASK=1 FLAGSCALE_DEFER_LOSS_SYNC=1 \
  PYTHONPATH=/tmp/opencode/pydeps:/workspace/FlagScale python3 scripts/trace_slow_step_phases.py \
  --out /tmp/trace_on.json --steps 45
# 多卡健康探针（完整 2-card on/off 复测命令见 multi_card/health_and_attempts.json）
timeout -k 1 5 env CUDA_VISIBLE_DEVICES=3 XPU_EVENT_KL3_ENABLE=0 OMP_NUM_THREADS=1 \
  python3 scripts/red_probe.py
# 回退：所有开关默认 0；或对源码树回退补丁/关闭开关即可
patch -R -p1 -d /workspace/FlagScale < results/strict-safe-host-2026-12-16/scripts/strict_safe_host_candidate.patch
```

**开关消融**（同进程交替 4-step block，baseline 约 2585 ms/step，清洗配对）：
- `defer` 单独：−7.7 / −16.2 ms（保留）。
- `fast_attn_mask` 单独：约 +1 ms（单独无显著收益，保留用于与 pinned 组合）。
- `pinned` 单独：`move_features` wall 191→15 ms 但总 wall 不变（单独 GPU-bound）。
- `pinned+fast_attn_mask`：−17 / −32 ms；`+defer`：−31 / −29 ms（最终三开关）。
- `+precompute_position_ids`：+1.1 / +3.4 ms（REJECTED）；`+独立分词 worker v2`：
  −3.9 / +7.7 ms 且 8 s spawn（REJECTED）。

**多卡（历史记录，2026-12-24 已被文首「多卡现状」覆盖——本段卡 1/2/4/5/7 挂起、卡 6 corrupted chunks、两卡 FSDP2 240s 超时等读数混入探针 rank 挤卡 bug）**：PENDING / 平台阻塞。刷新健康探针（`multi_card/health_and_attempts.json`，
`red_probe.py` 见 `scripts/red_probe.py`）：卡 0、3 通过（0.25/0.72 s）；卡 1/2/4/5/7
在 device sync 挂起被 5s timeout 杀死（rc=137）；卡 6 `free(): corrupted unsorted
chunks`（rc=137）。卡 0,3 上已尝试 FSDP2 两卡原始入口（`XPU_EVENT_KL3_ENABLE=0`
+ single-stream + phase sync，80/8，三开关 on），`rc=124` 240s 超时，未到任何
optimizer step：共享 `faulthandler.log`（已附 `logs/.../2card/faulthandler.log`）
显示两处 rank 最后阶段分别为 `apply_fsdp2→fully_shard→_move_states_to_device`
（模型放置）和首次 forward `embedding_batch→foreach_all_gather→all_gather_into_tensor`
（集合通信等待）；已清理进程、未反复长挂起。3 卡新候选未跑；旧 `all_fixed`
3 卡 6/3/2 + phase sync 5/5 只对应旧配置，不映射到新候选。完整无省略号探针、
单卡、两卡 on/off 复测命令见 `health_and_attempts.json`；多卡恢复后按要求按 rank
分文件采集栈和最后完成阶段（并记录通信等待及 train/val/test 切换）。

证据：`results/strict-safe-host-2026-12-16/`、
`logs/strict-safe-host-2026-12-16/`、`scripts/strict_trajectory_fast.py`、
`scripts/probe_strict_safe_short.py`、
`scripts/test_trajectory_compare_counterexamples.py`、
`scripts/run_strict_safe_host_ab.sh`、`scripts/run_strict_safe_host_300.sh`、
`candidate_record.json`。

### 4.3 多卡边界与回退（2026-12-05/09 历史；12-24 现状见文首「多卡现状」）

- 3 卡逐 rank wall 的 max spread 为 1.7 ms（native_reset）到 28.4 ms
  （all_reset r3），小于 0.6%；argmax rank 在 0/1/2 之间轮换，没有固定慢 rank。
- 3 卡 max-rank 汇总吞吐 24.22 → 24.21 samples/s（约 -0.05%，**2026-12-05
  benchmark，历史**）；当前 trainer 已在 §4.4 恢复，但热态仍与 native 基本持平，
  不能宣称多卡加速。
- 实际可用卡：3/4/5/6；卡 0/1/2/7 仍故障（health 探针见 #16）。PCIe fallback
  `no XPULINK ring found` 是当前通信上限；若 XPULINK 正常，需要重新测通信重叠。
- 回退：单卡 native 厂商 kernel 路径始终可跑（3 次）；3 卡 native 在 §4.4 的
  workaround 下 10/10 通过（96.9–104.1 s；其中 9 次 workaround 为
  96.9–102.2 s），可作为当前 trainer 回退；关闭 workaround 时仍在首步
  `_ALLGATHER_BASE` 超时。fixed GELU/FAST 不可用时回退 FAST-only/native
  不影响功能；严格 300 步阈值连 vendor fused AdamW 也 FAIL，不能单独归因
  FlagGems。

### 4.4 2026-12-08/09 三卡恢复与最终验收（PASS，带平台事件记录）

**最小用例与第一处分歧**

- 2 卡 3/6 native（同 bf16、同输入顺序、grad accum 4）在事件队列开启时首步
  `_ALLGATHER_BASE` 4,204,892/12,596,224、600 s 超时；单独
  `KD_USE_AUTOTUNE=0` 仍超时；单独 `XPU_EVENT_KL3_ENABLE=0` 时 2 个完整
  optimizer step 通过。
- 逐 rank trace（`dist.all_gather_into_tensor` / `reduce_scatter_tensor`，见
  `results/trainer-3card-recovered/first_divergence.json`）：combo step 8，
  seq 7629 三个 rank 都进入并返回同一 `_ALLGATHER_BASE`
  4,204,892→12,614,676（`async_op=False`）。rank2 的 enter/done 为
  `1796733745.729036` / `1796733745.729282`（约 247 µs）；rank0/1 继续进入
  seq 7630–7633，rank2 在 7629 返回后没有下一次 collective enter。**首个可观察
  差异是 7629 返回之后**：rank0/1 继续、rank2 停在返回点；`done` 只是 Python
  调用返回，设备侧完成/首错仍需用模块、参数、stream、event 的短窗口 trace 定位。
  不是张量、dtype 或调用顺序不同。
- 3 卡 2/3/6 同尺寸 raw all-gather 全部 `output_ok=True`：4,204,892
  0.54–0.64 s，6,298,112 0.001–0.002 s，88,483,842 0.010 s
  （`logs/trainer-3card-recovered/allgather_236_3card.log`）。2 卡 3/6 的
  6,298,112 也通过（0.335–0.444 s，`allgather_36_2card.log`）。

**workaround（三者合起来才稳定）**

1. `XPU_EVENT_KL3_ENABLE=0`：关闭 vendor event queue。只关它，native 600/256
   可通过，但 GELU/FAST/combo 仍会在 `_ALLGATHER_BASE` 超时。
2. `FLAGSCALE_FSDP2_SINGLE_COMM_STREAM=1`：`parallel.py` 的
   `install_fsdp2_single_comm_stream()` 把 FSDP2 的 copy-in、all-gather、
   reduce-scatter 放到当前 stream。只开它、事件队列开启时仍在首步
   `SeqNum=2` 超时。
3. `FLAGSCALE_FSDP2_PHASE_SYNC=1`：在 validation/test 前
   `torch.cuda.synchronize(device)`，drain 训练尾部 collective。没有它，combo
   6/3/2 在 9 次里出现 1 次 **train→validation 边界** `CUDA error: no error`；
   修正后 5/5 完整通过；两次 sync 实测 0.0–0.2 ms，不再有可测开销。
   修正前的 105.2–137.3 s 是 no_grad 误装 + 轮间波动，仅作 bug 证据。

代码补丁：`scripts/fsdp2_single_comm_stream.patch`；phase sync 在
`train_retrieval.py` 中以 env 门控，默认关闭，可整体回退。

**3 卡 600 samples/rank、eval/test 256（原始入口，15 steps；未注明为 warm cache）**

| 配置 | 物理卡组（rank0/1/2） | 运行 | 时间 (s) | train / val / test |
|---|---|---|---|---|
| native（无 workaround） | 2/3/6 | 1 | 104.1 | 0.755804 / 1.272060 / 1.276933 |
| native | 2/3/6 | 3 | 100.7 / 99.3 / 97.2 | 三次均相同 |
| native（早期 fix） | 2/3/6 | 1 | 102.0 | 0.755804 / 1.272060 / 1.276933 |
| native | 6/3/2 | 5 | 98.3 / 96.9 / 99.4 / 99.9 / 102.2 | 五次均相同 |
| GELU-only | 2/3/6 | 2 | 100.5（warm）/ 614.7（cold） | 0.755718 / 1.271538 / 1.277172 |
| GELU-only | 6/3/2 | 4 通过 + 1 失败 | 100.8–102.3 | 失败在 step 10，rank1 `CUDA error: no error`；随后 4 次通过 |
| FAST-only | 2/3/6 | 1 | 102.2 | 0.755770 / 1.271259 / 1.277140 |
| FAST-only（tune1/tune0） | 6/3/2 | 4 通过 + 2 SIGSEGV | 99.8–101.0 | 两次 SIGSEGV 分别在 step 3/4，属平台 transient |
| combo（无 phase sync；修正后） | 6/3/2 | 3 | 102.0 / 104.8 / 102.5 | 3/3；sync 开关关闭 |
| **combo（最终，phase sync；修正后）** | **6/3/2** | **5** | **100.6 / 102.8 / 103.1 / 103.4 / 105.1** | **5/5，train/val/test 全部完成** |
| combo（修正前，no_grad 误装） | 6/3/2 | 5 | 105.2–137.3 | 5/5，但 eval 带梯度；仅作 bug 证据，不作性能口径 |

- **稳定性**：native 10/10（9 次 workaround + 1 次 104.1 s 无 workaround；
  9 次 workaround 为 102.0 / 100.7 / 99.3 / 97.2 / 98.3 / 96.9 / 99.4 /
  99.9 / 102.2 s，median 99.4）；最终 combo（修正后 phase sync）5/5；
  GELU-only 6/7；FAST-only 4/6（诊断路径有平台 SIGSEGV）。最终 combo 的 5/5
  覆盖了此前唯一的 train→validation 边界失败。
- **no_grad 修正**：复审指出 phase-sync 补丁把 `@torch.no_grad()` 装到了
  helper 上；已把 helper 移到装饰器之前，`evaluate_epoch` 保留
  `@torch.no_grad()`，并加运行时断言。CPU 测试
  `test_evaluate_no_grad.py` 在 FlagScale/FlagScale-stock 均 PASS。修正后
  validation 的 `torch.is_grad_enabled()` 为 false。
- **性能（修正后 A/B）**：native 9 次 workaround median **99.4 s**
  （1800 samples ≈ **18.11 samples/s**，含 val/test 的整作业折算）；最终
  combo phase-sync 5 次 median **103.1 s**（≈ **17.46 samples/s**，时间
  +3.7% / 吞吐 -3.6%）。同映射/同 cache、仅切 phase sync 的修正后 A/B：
  sync-off 3 次 **102.0 / 104.8 / 102.5 s**（median 102.5），sync-on 5 次
  median **103.1 s**（+0.6%，在轮间波动内）；两次同步实测 **0.0–0.2 ms**。
  复审提到的更早一批 no-sync 是 native **98.3 s**、combo **100.8 s**
  （+2.5% / -2.5%），方向一致：**未观察到三卡加速**。修正前的 +9.2% 主要来自
  no_grad 误装导致的带梯度评估和轮间波动，该口径已撤回。单卡 final 仍是
  **-12.9% / +11.8%**，性能建议保持单卡 all_fixed。
- **phase_sync 实际命中**（`logs/trainer-3card-recovered/nograd_combo_632_sync1_r*.log`）：
  `stage=validation enabled=true elapsed_ms=0.0`、
  `stage=test enabled=true elapsed_ms=0.1–0.2`；关闭时记录
  `enabled=false`。native A/B：sync off 102.1 s、sync on 101.0 s。
  no_grad 回归测试日志 `logs/trainer-3card-recovered/test_evaluate_no_grad.log`
  （FlagScale 与 FlagScale-stock 均 PASS）。
- 输入 trace（native 600/256）：三个 rank 各 **60 micro-batch / 15 steps /
  每步 4 个**（`results/trainer-3card-recovered/input-trace/`）。trace wrapper
  在 validation 的 `torch.ops.fsdp.all_gather_copy_in` 报 TypeError，属 wrapper
  限制；val/test 以干净原始入口为准。
- **平台事件**：诊断 FAST-only 6/6 中 2 次 SIGSEGV、GELU-only 7 次中 1 次
  `CUDA error: no error`，dmesg 有 `KL_XID_KERNEL_EXCEPTION`；native 10/10 未
  出现，最终 combo + phase sync 5/5 未出现。判断为反复 JIT/FAST 负载下的
  平台 transient，不影响最终 combo 验收；建议 vendor 继续监控这些签名。
- **三卡同输入覆盖（最终 combo vs native）**：6/3/2、seed 42、80/8，
  native 与最终 combo 在三个 rank 的前 8 个 micro-batch texts/tokens/masks
  指纹全部一致（`results/trainer-3card-recovered/same_input_compare_final.json`）；
  2-step 窗口 loss：native 1.075940/0.896448，combo 1.076575/0.897168
  （abs 6e-4/7e-4）。
- **逐 rank 一步精度（修正后）**：loss rel 为 **0.1037% / 0.3079% /
  0.0022%**（rank0/1/2）。同输入 1-step FSDP2 捕获（
  `fsdp2_same_input_compare_elementwise.json`）：
  - 裁剪前 grad norm rel **17.63% / 17.78% / 18.59%**；**裁剪后梯度范数大小
    的相对差** 0.38% / 0.25% / 0.42%（这是 norm magnitude，不是逐元素差）；
  - 裁剪前 grad 固定切片（每个同名本地分片前 256 元素）：
    全局拼接 rel L2 **49.8% / 50.9% / 42.5%**，max_abs 0.0298 / 0.1494 /
    0.0341；逐张量 rel L2 max/median 为 **2.706373/0.256152、
    2.589913/0.281463、2.528360/0.273020**；
  - 参数增量固定切片：全局 rel L2 57.6% / 59.6% / 62.3%，max_abs 6.1e-5；
    逐张量 max/median 为 **2.126335/0.346831、2.0/0.400394、
    2.657321/0.366642**；
  - update norm rel 0.0425% / 0.0476% / 0.0443%；
  - **3 卡 fused AdamW 两边都是 false（DTensor guard）**。
  切片相对 L2 对近零 bias 很敏感，需同时看 max_abs 和全局范数；裁剪前梯度
  差异明显，裁剪后才收敛到约 0.3–0.4%。这说明 3 卡严格数值 FAIL 与输入/算子
  差异一致，不是“逐元素完全一致”；任务级 loss 仍通过。
  pre-clip 切片由 `scripts/fsdp2_step_capture.py` 在 `clip_grad_norm_` **之前**
  记录；CPU 汇总命令：

  ```bash
  python3 scripts/summarize_fsdp2_slices.py     --native-dir results/trainer-3card-recovered/fsdp2-step-elementwise-native     --combo-dir results/trainer-3card-recovered/fsdp2-step-elementwise-combo     --out results/trainer-3card-recovered/fsdp2_same_input_compare_elementwise.json
  ```
- **两条失败路径的首错记录**（`results/trainer-3card-recovered/failure_localization.json`）：
  - GELU-only 6/3/2：step 10，rank1 / 卡 3 / PCI `0000:2e:00`，本地时间
    2026-12-08 22:43:43.398（epoch 1796741023.398），推断 PID 3183395；
    `CUDA error: no error`。同配置随后 4/4 通过；native 5/5、FAST 4 通过
    + 2 SIGSEGV。该时间窗已滚出 dmesg，无法绑定 `KL_XID`。
  - combo 2/3/6：step 15 后 validation，rank0 / 卡 2 / PCI `0000:1c:00`，本地
    时间 2026-12-08 22:15:30.424（epoch 1796739330.424），推断 PID 3177643；
    `CUDA error: no error`。同配置 r4/r5 通过；native 3/3、FAST 1/1。该时间窗
    也已滚出 dmesg。
  - 两次都发生在 FlagGems GELU 启用的配置；最终 6/3/2 + no_grad + phase sync
    5/5 未复现。精确 kernel ↔ `KL_XID` 绑定仍缺原始 dmesg 窗口，已列为 vendor
    复现请求，不把未验证的 kernel 名称写死。
- **同输入对照**（`results/trainer-3card-recovered/same_input_compare.json`）：
  6/3/2 上 native vs GELU-only、seed 42、80/8，前 8 个 micro-batch 在三个
  rank 的 texts/tokens/masks 指纹全部一致；差异只在 GELU 实现。GELU 那次的
  eval wrapper 失败不影响训练窗口对照。
- 结论：**3 卡最终配置 PASS**（6/3/2 + event off + single-stream + phase sync，
  5/5 完整 train/val/test；native 10/10 作为回退）。最终 combo 比 native 慢约
  3.7%（整作业含 val/test；phase sync 实测 0.0–0.2 ms），3 卡不作为性能推荐；
  单卡 all_fixed 的 -12.9%/+11.8% 仍是主结果。Issue #9 待同一候选通过严格精度并确认稳定加速后申请结项。

## 5. 结论与建议

1. **撤回**初版“final `all` 没有收益、显著回退”的结论。两个回退数分别是
   stock-vs-fixed FlagGems 和 no-reset-JIT 的 harness 错误。
2. final `all`（fixed FlagGems GELU + FAST GEMM + fused AdamW）单卡有稳定收益：
   **benchmark -8.4% 时间 / +10.9% 整窗口吞吐；原始 `train_retrieval.py` 入口
  -12.9% 时间 / +11.8% 整窗口吞吐**（各 3 次独立运行，窗口 6–15）。原始入口是最终答复。
3. 三卡 FSDP2 历史 step-level benchmark 基本中性（-0.4% 时间 / 约 -0.05%
   吞吐）。2026-12-09 原始入口最终验收：native 10/10，最终 combo
   （6/3/2 + phase sync）5/5，native warm median **99.4 s / 18.11 samples/s**，
   最终 combo median **103.1 s / 17.46 samples/s**（时间 +3.7% / 吞吐
   -3.6%，含 val/test 的整作业折算；phase sync 实测 0.0–0.2 ms）。XCCL 仍是
   `no XPULINK ring found -> PCIE fallback`。
   诊断 FAST-only/GELU-only 有少量平台 SIGSEGV/KL_XID transient；native 和
   最终 combo 未出现。3 卡最终配置记 **PASS（带平台事件记录）**，3 卡不作为
   性能推荐；单卡 all_fixed 的 -12.9%/+11.8% 仍是主结果。3 卡不宣称质量。
4. 严格 300 步数值判据仍 **FAIL**；quality-v1 点估计仍 **PASS**（见 #17）。
   本轮补齐了三 seed 关键对照：最小加速候选 `gelu_bwd_only` 与全 native 算子
   + vendor `fused=True` AdamW（无 FlagGems/FAST）在 **42/43/44 三 seed 全部
   FAIL**；first-over 在 65–191 之间漂移，`all_bwd` seed42 也在 step130 越界。
   因此严格阈值是 bf16 混沌放大的链路诊断，**不能作为 FlagGems GELU/FAST 的
   单独归因门槛**；唯一 PASS 是全 native/unfused/FAST off 基线。fixed FlagGems
   仍是性能 workaround，Issue #9 保持 open。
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

**2026-12-08 复审补充**：`run_trainer_3card_switch_probe.sh` 的 native 失败分支
原来打印 `BLOCKED` 后仍 `exit 0`，会把“基线失败、其余配置未跑”误报为成功。
现在透传 native 的失败码（`exit "${STATUS[native]:-2}"`），并新增
`scripts/test_switch_probe_failure.sh`：CPU 替身让 native 返回 23，整套必须
非零退出、保留 `native baseline BLOCKED` 信息、且不再跑其余配置。日志
`logs/trainer-3card-recovered/switch_probe_cpu_counterexample.log`（`TEST PASS:
native rc=23 -> probe rc=23`）。原始错误仍保留在子日志中，便于和平台超时区分。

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

# 原始训练入口：native / stock selective / fixed GELU / final all 各 3 次
bash scripts/run_trainer_entry_suite.sh
# 3 卡 workaround 补丁（先装，再启动；env 门控）
bash scripts/apply_fsdp2_workarounds.sh /workspace/FlagScale
bash scripts/apply_fsdp2_workarounds.sh /workspace/FlagScale-stock

# 3 卡 final 原始入口：显式 NPROC/PARALLEL/CARDS，不能依赖默认值
NPROC=3 PARALLEL=fsdp2 CARDS=6,3,2 \
XPU_EVENT_KL3_ENABLE=0 FLAGSCALE_FSDP2_SINGLE_COMM_STREAM=1 FLAGSCALE_FSDP2_PHASE_SYNC=1 \
MAX_SAMPLES=600 EVAL_MAX_SAMPLES=256 \
FS_TREE=/workspace/FlagScale FG_TREE=/workspace/FlagGems-fixed/src \
USE_FLAGGEMS_CFG=true FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin \
FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1 \
bash scripts/run_trainer_entry.sh combo_632_fix 1

# 逐 rank collective trace（复现首分歧用的 2/3/6 卡序，显式 NPROC/PARALLEL/CARDS）
NPROC=3 PARALLEL=fsdp2 CARDS=2,3,6 \
XPU_EVENT_KL3_ENABLE=0 FLAGSCALE_COLLECTIVE_TRACE_DIR=/tmp/collective-trace \
FLAGSCALE_PG_TIMEOUT_SEC=90 \
FS_TREE=/workspace/FlagScale FG_TREE=/workspace/FlagGems-fixed/src \
USE_FLAGGEMS_CFG=true FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin \
FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1 \
TRAIN_SCRIPT=/workspace/evidence/train_with_collective_trace.py \
bash scripts/run_trainer_entry.sh combo_trace 1

# 启动输出核对：
# trainer-entry: ... nproc=3 parallel=fsdp2 cards=6,3,2 ...
# trainer-entry workarounds: xpu_event=0 single_stream=1 phase_sync=1 world_size=3
# [rank-map] RANK=0/1/2 LOCAL_RANK=... CUDA_VISIBLE_DEVICES=6,3,2 ...

# 实际启动输出（logs/trainer-3card-recovered/final_startup_632.log）：
# trainer-entry: name=final_startup_632 rep=1 nproc=3 parallel=fsdp2 cards=6,3,2 ...
# trainer-entry workarounds: xpu_event=0 single_stream=1 phase_sync=1 world_size=3
# [rank-map] RANK=2 LOCAL_RANK=2 CUDA_VISIBLE_DEVICES=6,3,2 ...
# [rank-map] RANK=1 LOCAL_RANK=1 CUDA_VISIBLE_DEVICES=6,3,2 ...
# [rank-map] RANK=0 LOCAL_RANK=0 CUDA_VISIBLE_DEVICES=6,3,2 ...

# 汇总：默认读 results/single 与 results/fsdp2-reset3；
# 缺少 run/rank/step 时非零退出，不会静默复用旧文件。
python3 scripts/perf_summarize.py --root results --out results/summary.json
```

- 安装器验收：空源码目录 rc=2、fresh tree 两个补丁均应用、再次运行输出
  `already applied`、已应用树输出 `already applied`；日志
  `logs/trainer-3card-recovered/installer_{empty,fresh,fresh_again,applied}.log`。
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
- 原始入口：`results/trainer-entry/summary.json`、`run_envs/`、`configs/`、
  `input-fingerprint-{native,all_fixed}.json`、`optimizer-probe.json`；
  日志 `logs/trainer-entry/`
- 3 卡原始入口/边界（历史）：`results/trainer-entry-3card/`、`logs/trainer-entry-3card/`
- **GELU 前向/反向拆分与 300 步复测（2026-12-10）**：
  `results/gelu-split-2026-12-10/summary.json`、`three_seed_summary.json`、
  `three_seed_gelu_bwd_only.json`、native/`gelu_bwd_only`/`strict_safe_fused`/
  `strict_native_fused` 各 seed summary、`all_bwd_seed42.summary.json`、逐 seed
  `final_compare_*.json`、`criteria_trajectory_v1.json`、card2/card6 事件 JSON；
  `logs/gelu-split-2026-12-10/`；脚本 `trajectory_candidate_compare.py`、
  `compare_three_seeds.py`、`numerics_trajectory.py`；step0 拆分
  `step0-same-tree/gelu_impl_isolation.json`。
- **单卡 GELU 拆分性能（2026-12-10）**：
  `results/trainer-entry-gelu-bwd-2026-12-10/summary.json`、`run_envs/`、
  `configs/`；`logs/trainer-entry-gelu-bwd-2026-12-10/`（5 配置 × 3 runs，
  native/gelu_bwd/all_bwd/strict_safe/strict_native）。
- **数据准备候选（2026-12-11，REJECTED）**：
  `results/token-prefetch-ab-2026-12-11/summary.json`、
  `logs/token-prefetch-ab-2026-12-11/`；脚本 `probe_tokenization_cost.py`、
  补丁 `token_prefetch.patch`。
- **独立分词 worker 候选（2026-12-15/16，INCONCLUSIVE/平台阻塞）**：
  `results/token-worker-ab-2026-12-15/summary.json`、
  `logs/token-worker-ab-2026-12-15/`、补丁 `scripts/token_worker.patch`。
- **严格安全主机调度候选（2026-12-16/17，最终源码，默认关闭）**：
  `results/strict-safe-host-2026-12-16/{candidate_record.json,three_seed_compare.json,performance_3run.json,scripts/,step0/,strict_s42/,strict_s43/,strict_s44/,control_s42/,quality/,ab/,short/,multi_card/,long_ab_v3/}`、
  两份 criteria、`logs/strict-safe-host-2026-12-16/{long-ab-v3,ab-v2,2card,short}/`、脚本
  `strict_trajectory_fast.py`、`probe_strict_safe_short.py`、
  `test_trajectory_compare_counterexamples.py`、`test_summarize_long_ab_counterexamples.py`、
  `trajectory_candidate_compare.py`、`compare_three_seeds.py`、
  `run_strict_safe_host_ab.sh`、`run_long_ab_v3.sh`、`run_long_ab_v4.sh`、
  `run_strict_safe_host_300.sh`、`trace_slow_step_phases.py`、`summarize_long_ab.py`、
  `align_slow_steps.py`、`train_with_inproc_evidence.py`、`red_probe.py`、
  `sample_host_rss.py`、`capture_device_context.py`；
  `results/strict-safe-host-2026-12-17/long_ab_v4_isolated/`（隔离复测计划/勘误/
  summary/slow_step_analysis/context summary、`runs/<name>/` 含 `inproc_evidence.json`）、
  `logs/strict-safe-host-2026-12-17/long-ab-v4-isolated/`；其中 `long_ab_v3/` 含原计划、
  `long_ab_plan_errata.json`、`watcher_events_excerpt.jsonl`、`slow_step_analysis.json`、
  `short_trace_*`。
- **布局 trace（2026-12-15）**：`results/layout-trace-2026-12-15/summary.json`、
  `qkv_shared_cast.json`、`qkv_layer_summary.json`、`qkv_layer_kernels.json`、
  `linear_groups.json`、`backward_branches.json`、`probe_metadata.json`、
  `reuse-summary.json`、`repro_clean_test.json`、`records.jsonl`、
  `logs/layout-trace-2026-12-15/`（含 `clean-tree/` 非默认树验证日志）；
  脚本 `probe_layout_ops.py`、`probe_layout_reuse.py`、
  `summarize_layout_reuse.py`、`test_layout_reuse_summary.py`、
  `summarize_linear_groups.py`、`test_linear_groups_summary.py`、
  `probe_qkv_layer.py`、`profile_qkv_layer_kernels.py`、
  `probe_linear_groups.py`、`probe_qkv_backward_branches.py`；QKV 候选探针
  `step0_run.py --qkv-cast-mode shared|independent`。
- **3 卡恢复（2026-12-08/09）**：`results/trainer-3card-recovered/summary.json`、
  `group_table.json`、`first_divergence.json`、`failure_localization.json`、
  `same_input_compare.json`、`same_input_compare_final.json`、
  `fsdp2_same_input_compare.json`、`numerics-300step-divergence.json`、
  `numerics-step130/`、`gelu-backward-replay/`、`step0-same-tree/`、
  `fsdp2_same_input_compare_elementwise.json`、`input-trace/`、
  `input-trace-632/`、`input-trace-632-final/`、`collective-trace/`；
  日志 `logs/trainer-3card-recovered/`（native 10 份含 102.0/99.9/102.2、
  GELU/FAST/combo、修正后 no_grad A/B、2 卡最小用例、raw all-gather、
  cold/warm、CPU 反例、installer 测试）；补丁
  `scripts/fsdp2_single_comm_stream.patch`、`scripts/fsdp2_phase_sync.patch`；
  step130/3-card 捕获脚本 `numerics_trajectory_capture.py`、
  `compare_step130.py`、`fsdp2_step_capture.py`；GELU 同状态重放
  `numerics_gelu_replay_capture.py`、`numerics_gelu_backward_replay.py`、
  `numerics_gelu_forward_compare.py`。
- final all_fixed profile：`results/profile-card5/{native,all_fixed,categories}.json`
- 质量：PR #17 的 `results/numerics-2026-12-03-quality-300step/quality_verdict.json`
  和 `round-2026-12-02/README.md` §26（本报告 §4.1/4.2 引用）

## 8. 原始训练入口（`train_retrieval.py`）验收（2026-12-07）

入口是仓库自己的 `flagscale.train.train_retrieval`，配置由 `compose_train_cfg.py`
从原始 `bge_m3.yaml` 组合（batch 10、gradient accumulation 4、`max_samples=600`、
max_length 512、T2Ranking 真实长度分布），不是独立 benchmark 入口。每个配置 3 个
独立进程（gemm/glue 各 1 个，配合 benchmark 的 3 次消融）；FlagGems 配置先跑一次
r0 预热 per-config cache，再跑 r1–r3；每一步的 wall 由外部时间戳从 trainer 的
`optimizer_step=N` 行提取。

```bash
# 例：final all，卡 6，600 samples，3 次独立运行（suite 会先 r0 预热再 r1-r3）
MAX_SAMPLES=600 EVAL_MAX_SAMPLES=256 FS_TREE=/workspace/FlagScale \
  FG_TREE=/workspace/FlagGems-fixed/src USE_FLAGGEMS_CFG=true \
  FLAGGEMS_INCLUDE=gelu,gelu_backward GEMS_VENDOR=kunlunxin \
  FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1 \
  TRAIN_CARD=6 bash scripts/run_trainer_entry.sh all_fixed 1
# 整套：bash scripts/run_trainer_entry_suite.sh
```

### 8.1 实际加载的源码/开关

| 配置 | FlagScale 树 | 实际 `flag_gems` | use_flaggems | fused AdamW | FAST | 源码哈希（train_retrieval / flaggems.py / GELU） |
|---|---|---|---|---|---|---|
| native | stock | 未启用（site-packages 仅可导入） | false | 0 | — | `53a5b8a8…` / `cff9890b…` / — |
| stock_selective | patched | **site-packages stock** | true | 0 | — | `7444a914…` / `725d26f9…` / — |
| gelu_fixed | patched | fixed `/workspace/FlagGems-fixed/src` | true | 0 | — | `7444a914…` / `725d26f9…` / `e9c72e11…` |
| all_fixed | patched | fixed `/workspace/FlagGems-fixed/src` | true | auto → **true**（单卡） | 1/1 | `7444a914…` / `725d26f9…` / `e9c72e11…` |
| gemm | stock | 未启用 | false | 0 | 1/1 | `53a5b8a8…` / `cff9890b…` / — |
| glue | stock | 未启用 | false | 0 | linear_fusion=0 | `53a5b8a8…` / `cff9890b…` / — |

- 每个 run 的 `run_env.json` 记录了实际 `flag_gems.__file__` 和 GELU 哈希；单卡
  `all_fixed` 的 optimizer probe 为 `fused=true`（`results/trainer-entry/optimizer-probe.json`）。
- `stock_selective` 是“原始 selective enable + 旧 stock `pow` GELU”；它复现了
  `gelu_backward_none` 的 libdevice `pow` 回退，不代表 final。
- `all_fixed` 与 §1–§3 的 benchmark、PR #17 quality-v1 配置一致。

### 8.2 原始入口完整 step 结果（3 次独立运行）

| 配置 | runs | median (ms) | p50/p95 | 整窗口 samples/s | 时间 vs native | 吞吐 vs native | r0 冷启动首步 | warm 首步 | startup | eval+test | final save |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 3 | 2812.2 | 2782.9/3042.8 | 14.62 | — | — | 2.85 s（无编译） | 2.85 s | 13.06 s | 12.94 s | 1.09 s |
| stock_selective | 3 | 6618.8 | 6521.7/7263.9 | 6.23 | **+135.4%** | **-57.4%** | 48.19 s | 6.85 s | 12.41 s | 12.44 s | 0.85 s |
| gelu_fixed | 3 | 2489.9 | 2440.1/2651.9 | 16.38 | **-11.5%** | **+12.0%** | 45.58 s | 3.27 s | 12.94 s | 12.46 s | 1.06 s |
| **all_fixed (final)** | **3** | **2450.6** | **2484.2/2629.0** | **16.34** | **-12.9%** | **+11.8%** | **44.91 s** | **3.37 s** | **12.38 s** | **12.93 s** | **1.10 s** |
| gemm | 1 | 2791.5 | 2751.8/2988.2 | 14.67 | -0.7% | +0.4% | 2.90 s | 2.90 s | 12.78 s | 13.06 s | 1.16 s |
| glue | 1 | 2786.1 | 2754.0/3044.7 | 14.85 | -0.9% | +1.6% | 2.76 s | 2.76 s | 12.45 s | 11.25 s | 0.64 s |

- 窗口固定为 optimizer steps 6–15（10 步/400 samples/run；3 次共 1200；gemm/glue 400）。
  三次 `all_fixed` 的 per-run median：2450.6 / 2539.4 / 2424.4 ms；native：
  2808.1 / 2812.2 / 2819.2 ms。**每一次 all_fixed 都低于每一次 native**；波动
  4.7% 大于 native 0.4%，但方向稳定。整窗口吞吐 16.496 / 15.902 / 16.652 vs
  native 14.655 / 14.591 / 14.614。
- `all_fixed` vs `gelu_fixed`：median -1.6%，整窗口吞吐 -0.2%（16.34 vs 16.38），
  在轮间波动内；最终配置的主要收益来自 fixed GELU，FAST/fused 是小的附加项。
- 计时窗口是 `optimizer_step=N` 到 N+1：包含 trainer 的数据加载/tokenize、前反向、
  optimizer 和 trainer 内的同步；**不含** startup、validation/test、final checkpoint
  save。后三者单独列在上表；eval+test 约 12.4–13.1 s，final save 约 0.6–1.2 s。
- `r0 冷启动首步` 是 fresh cache 的第一次 `parallelism→step1`；`warm 首步` 是
  r1–r3（复用 r0 cache）的首步。前者 44.9–48.2 s 是部署时要计入的 shape 编译成本，
  后者 3.27–6.85 s 是稳态；`stock_selective` 的 6.85 s 仍受 `pow` 影响。
- 原始入口的 `all_fixed` **-12.9% 时间/+11.8% 吞吐** 比 benchmark 的 -8.4%/+10.9%
  更大；两者数据顺序不同（trainer 调 `set_epoch(1)`，benchmark 重置 loader）且
  trainer 包含数据/tokenize。两者都保留，原始入口作为最终答复。

### 8.3 输入指纹（实际训练取数）

`train_with_input_trace.py` 在 **train_epoch 实际拉取 batch 的位置**包住 train
loader，记录 60 个 micro-batch 的顺序、字段文本 SHA、token/mask SHA、长度、行数、
token 数和时间戳；不是独立重建 loader。

| 证据 | 结果 |
|---|---|
| native vs all_fixed 全 60 micro-batches | **60/60 完全一致**（texts/ids/mask/length/tokens） |
| 计时窗口 steps 6–15（micro 20–59，40 个） | **40/40 完全一致** |
| 单卡实际消费 | 60 micro-batches = 600 rows（配置 600） |
| 3 卡失败运行实际消费 | 每个 rank 2 micro-batches = 20 rows（配置每 rank 600；首步 4 micro-batches 未走完） |

证据：`results/trainer-input-trace/compare.json`、
`native_trace/r1/input-trace/rank0_input.jsonl`、
`all_fixed_trace/r1/input-trace/rank0_input.jsonl`；3 卡失败运行在
`results/trainer-3card-blocked/rank{0,1,2}_input.jsonl`。早期的独立重建指纹
（step1/step6）只作为补充，不再作为主证据。

## 9. 同批热点归因（native vs final）

profile 使用同一完整 step（4 个 micro-batch、含 optimizer、6 步 prewarm 后 reset
loader）；final 的 profile 在卡 5，native 也在卡 5（卡 6 的 final profile 在模型
构建时触发 error 299，见 §9.4）。device 时间是 kernel 自身时间，wall 是带 profiler
的 step wall；两者不能直接相加当收益。

### 9.1 分类耗时

| 类别 | native (ms) | all_fixed (ms) | Δ (ms) | 占 device 降幅 |
|---|---:|---:|---:|---:|
| GELU | 760.3 | 406.5 | **-353.8** | **81.2%** |
| GEMM | 634.7 | 566.3 | -68.4 | 15.7% |
| cast/transpose | 255.6 | 266.4 | +10.8 | -2.5% |
| attention | 191.4 | 191.1 | -0.3 | 0.1% |
| layernorm | 68.8 | 68.8 | 0.0 | 0 |
| reduce | 94.9 | 95.1 | +0.2 | -0.1% |
| optimizer（`fused_adamw`） | 0.0 | 14.3 | +14.3 | -3.3% |
| elementwise（混合类别） | 237.7 | 208.8 | -28.9 | 6.6% |
| other | 52.8 | 43.3 | -9.5 | 2.2% |
| **device 合计** | **2296.1** | **1860.6** | **-435.5** | **100%** |

- GELU 的 353.8 ms 来自 fixed backward：native 483.3 → fixed 232.0 ms；forward
  174.7 vs native 277.0 ms。stock `pow` backward 3919.0 ms，是 native 的 8.1×。
- **`fused_adamw` 已显式单列**：all_fixed 14.3 ms / 389 calls；native stock AdamW 的
  kernel 名不含 optimizer，仍混在 elementwise/other。因此 **elementwise 的 -28.9 ms
  不能全部归给 optimizer**；它和 other 的 -9.5 ms 只是类别差值，本轮只确认
  `fused_adamw` 14.3 ms。
- FAST GEMM 省 68.4 ms，但 cast/transpose 增加 10.8 ms（layout 转换），净 57.6 ms；
  `fused_adamw` 显式 14.3 ms 与 elementwise 的 -28.9 ms 是 optimizer/elementwise 的
  混合差值，净约 -14.6 ms。两者合计 72.2 ms，约占 device 降幅 16.6%；其余是 GELU。
- cast/transpose 本身仍是第二大类（255.6–266.4 ms，约 14% device），本 PR **没有**
  融合；attention/layernorm/reduce 也不是本 PR 的优化项。

### 9.2 wall vs device

| 运行 | wall (ms) | device (ms) | gap (ms) |
|---|---:|---:|---:|
| native（profile，卡 5） | 2965.4 | 2296.1 | 669.3（22.6%） |
| all_fixed（profile，卡 5） | 2712.1 | 1860.6 | 851.5（31.4%） |

- profiler wall 降 253.3 ms，device 降 435.5 ms；device 的降幅没有全部变成 wall，
  差额在 host launch、数据等待、同步和 profiler overhead。**不能把 kernel 时间相加
  当作 wall 收益**。
- 无 profiler 的原始入口主结果是 2812.2→2450.6 ms（-361.6 ms，窗口 6–15）；
  benchmark 主结果是 2653.9→2431.5 ms（-222.4 ms）。最终答复使用无 profiler 的
  运行；profile 只做类别归因。

### 9.3 shape/dtype 覆盖

| 算子 | 代表 shape | dtype | 每 step 调用 |
|---|---|---|---|
| GELU fwd/bwd | `[10, L, 4096]`，L 11–499 | bf16 | 480 + 480 |
| GEMM | M=10L，K=1024/4096，N=1024/4096 | bf16 | `fc_bf16_rn_*` 约 3.8k–4.7k |
| cast_te | `[10, L, 1024]` | bf16↔fp16/fp32 | 4800 |
| transpose_021_sdnn | `[10, L, 1024]` / `[10,12,L,64]` | fp16 | 1936–3184 |
| attention | `[10, 12, L, 64]` | bf16 | 480 |

- real length 分布：anchor 11–18、positive 39–447、negatives 150–499；
  batch 10 × accum 4。`max_length=512`；实际 padded length 由每字段 batch 内最长决定。
- fixed GELU 按 `tile_size`/shape 编译；r0 fresh cache 首步 44.9–48.2 s，之后
  同 shape 复用。常见长度预热/分桶是后续优化项。

### 9.4 设备/阻断

- 卡 6 的 final all_fixed profile 在 `build()` 模型搬到 device 时触发
  `error 299`（`wait for noc idle timeout` / `cuapiMemFree` 299），没有产生 JSON；
  `logs/profile_all_fixed_2026-12-07.log`。同一配置在卡 5 成功（本节的 profile），
  native 也在卡 5 复测；卡 6 随后仍可用于 native/benchmark。该 error 299 是设备
  上下文/稳定性问题，不是 kernel 结果；按 Issue #9 的“设备恢复”项保留为
  `hardware_status=unverified`。卡 0/1/2/7 仍故障，健康卡 3/4/5/6。
- 3 卡 final 原始入口的 XCCL `_ALLGATHER_BASE` timeout 是独立的多卡阻断（§4.2）；
  step-level benchmark 仍可跑，native 3 卡入口可跑。需要 XCCL/XPULINK owner 一起看
  trainer 的 gradient-accumulation + fixed GELU/FAST 路径。

# Before/After 基线对照（当前驱动，正式软件基线）

- 环境：PPU ZW810E，HGGC 13.0，**driver 1.5.1**，`max_shared_mem=262144`。
- 口径：这是当前驱动下的**可复现软件基线对照**（复审完成目标 1-3）；
  原始旧驱动 HGGC illegal memory access 的复现是独立的跨驱动验证项，
  不在此口径内。
- 工作负载：attention `(1, 16, 77, 80)` fp32 causal（MetaCLIP-2 Huge
  故障形状）+ mm `257×1280×3840` fp32（#9402 场景），同一候选配置集、
  同一设备上限，`TRITON_PRINT_AUTOTUNING=1`，全新 `FLAGGEMS_CACHE_DIR`
  强制完整 autotune（cachehit 复跑除外）。
- before = 未 patch 基线 `0d95c209`（site-packages，libentry sha256
  `a6bcda6d…` = fix.yaml `before_sha256`，不设 `PYTHONPATH`）。
- after = patched（`PYTHONPATH=/opt/FlagGems/src`）。
- 脚本：`tests/before_after_baseline.py`；原始日志：
  `baseline_before_run.log` / `baseline_after_run.log` /
  `baseline_after_cachehit_run.log`；结构化摘要：
  `before_after_baseline.json`。
- **判据自动判定**：脚本以 `--expect before|after|cachehit` 运行时按
  日志证据判定（before：两个目标算子各 ≥1 次 launch 期 OutOfResources
  且 0 预检跳过；after：0 次 OutOfResources 且两个目标算子各 ≥1 次预
  检跳过；cachehit：两个目标算子 0 次重 benchmark），前向误差超容差
  （attn 1e-5 / mm 1e-3）也判失败 —— 防护失效不再可能返回 0。判据已
  用本目录归档日志在 CPU 上验证（`tests/test_baseline_judge.py`，
  5/5：before 日志是 after 判据的负例，after 日志是 cachehit 判据的
  负例）。
- 计数口径：候选数 = **进入 benchmark 的候选配置数**
  （`Autotuning kernel <op>` 日志行数；每个被 benchmark 的配置都会
  launch）。

## attention（故障形状）——同一候选集的行为对照

| | before（未修复） | after（修复） |
|---|---|---|
| 超限配置（BLOCK_M=128, BLOCK_N=128, PRE_LOAD_V False/True × stages 3/4，共 4 个） | **被 launch**，由驱动在 launch 期拒绝：`Autotuning failed with out of resource: shared memory, Required: 524288/393216, Hardware limit: 262144`（共 4 次） | **launch 前跳过**：`Skip autotuning config … kernel requires 524288/393216 bytes …`（告警按 shared 值去重为 2 条），0 次 launch |
| 进入 benchmark 的候选配置数 | 33 | 29（4 个超限配置不再进入 benchmark） |
| launch 期 OutOfResources | 4 | **0** |
| 最佳配置 | BLOCK_M:64, BLOCK_N:32, PRE_LOAD_V:False, warps:8, stages:3 | **相同** |
| 前向结果 | 有限，CPU 参照偏差 4.768e-07 | **相同** |

## mm（257×1280×3840，#9402 场景）

4 个超限配置（**均为 num_stages=4**）逐项：

1. `BLOCK_M:64, BLOCK_N:128, BLOCK_K:128, warps:8, stages:4` → Required 294912
2. `BLOCK_M:32, BLOCK_N:64, BLOCK_K:256, warps:4, stages:4` → Required 294912
3. `BLOCK_M:128, BLOCK_N:256, BLOCK_K:64, warps:8, stages:4` → Required 294912
4. `BLOCK_M:256, BLOCK_N:128, BLOCK_K:64, warps:8, stages:4` → Required 294912

| | before（未修复） | after（修复） |
|---|---|---|
| 上述 4 个超限配置 | **被 launch**，launch 期拒绝 `Required: 294912, Hardware limit: 262144`（共 4 次） | **launch 前跳过**（告警去重为 1 条），0 次 launch |
| 进入 benchmark 的候选配置数 | 22 | 18（4 个超限配置不再进入 benchmark） |
| launch 期 OutOfResources | 4 | **0** |
| 最佳配置 | BLOCK_M:128, BLOCK_N:128, BLOCK_K:32, warps:8, stages:4 | **相同** |
| 前向结果 | 有限，CPU 参照偏差 2.670e-04 | **相同** |

## 缓存命中路径（after 复跑，同一 FLAGGEMS_CACHE_DIR）

- **两个目标算子**（`_attn_fwd`、`mm_kernel_general`）**0 次
  autotune**：best config 从持久配置缓存恢复后直接 launch；同次运行
  中非目标算子仍有调优（`mul_scalar_kernel` 调优 1 次，属正常行为，
  与本防护无关）；
- attention/mm 前向均有限（偏差同上），无 OutOfResources、无 illegal
  access —— 配置缓存命中路径行为不变，且恢复的合法 best config 正常
  launch（launch 前的门对恢复配置仍然生效，见 guard 回归 run 级用
  例与 `--expect cachehit` 判据）。

## 汇总（三次运行计数）

| 计数 | before | after | after 缓存命中 |
|---|---|---|---|
| launch 期 OutOfResources 拒绝 | 8 | 0 | 0 |
| 预检跳过 | 0 | 3（去重后） | 0（目标算子无 benchmark） |
| 目标算子重 benchmark | —（全量） | —（全量） | 0（`_attn_fwd`+`mm_kernel_general`；mul_scalar 调优 1 次不计） |
| 非法访存 | 0 | 0 | 0 |
| 退出码 | 0 | 0 | 0 |

## 口径声明

- before 的 `launch 后 OutOfResources` 是**当前 driver 1.5.1 的干净失
  败**，本对照将其固化为正式软件基线；它**不是**旧驱动 HGGC illegal
  memory access 的复现（同款超限 launch 在旧驱动/运行时组合上表现为内
  存破坏，该环境无法在本机重建）。
- 修复的语义：把"是否安全取决于驱动版本"的超限 launch，变为与驱动无
  关的"launch 前确定性跳过"。跨驱动（旧驱动故障容器）验证与平台部署
  验收为遗留项，条目维持 `draft`、`deployable=false`、
  `hardware_status=unverified`。

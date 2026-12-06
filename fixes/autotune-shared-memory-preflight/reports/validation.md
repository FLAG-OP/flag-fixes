# 验证记录：autotune-shared-memory-preflight

验证机：PPU ZW810E（64 SM，max_shared_mem=262144 字节）、HGGC 13.0、
driver 1.5.1；FlagGems 5.4.0+g0d95c2092（基线 `0d95c209`）、torch 2.11.0、
Triton 3.6.0（flagtree ppu fork）、transformers 5.19.0。命令与环境见
`results/regression_env.md`。

## 1. 根因证据（修复前采集）

- 编译缓存扫描（`results/shared_mem_scan.json`）：4416 个带 shared 元数据
  的编译产物中，42 个超设备上限（262144 字节），**全部是 `_attn_fwd`**，
  shared ∈ {393216, 524288, 720896}，ppu 后端、sm_80，形状特化与
  metaclip-huge 一致（head_dim 80 → HEAD_DIM 128、S=77/257 → BLOCK 128
  tile）。
- 修复前行为（未 patch 的 site-packages，`TRITON_PRINT_AUTOTUNING=1`，
  同形状同缓存）：同样 4 个超限配置被**发起 launch**、由驱动在 launch 期
  拒绝：`Autotuning failed with out of resource: shared memory, Required:
  524288/393216, Hardware limit: 262144`
  （`results/fixtest_before_excerpt.log`）。即超限配置确实到达 launch
  阶段；launch 是否安全取决于驱动 —— 故障容器（旧驱动组合）在同一位置
  报 HGGC illegal memory access。前后两个日志摘录是同一组 4 个配置的
  一一对应：修复前 launch 后拒绝，修复后 launch 前跳过。

## 2. 修复后验证（PPU，patched `PYTHONPATH=/opt/FlagGems/src`）

- `_attn_fwd` 完整 autotune（全新 FlagGems 配置缓存强制基准）：
  4 个超限配置（BLOCK_M=128, BLOCK_N=128, warps=8 × stages∈{3,4} ×
  PRE_LOAD_V∈{False,True}）在 launch 前被预检跳过，原始告警
  `Skip autotuning config ... kernel requires 524288/393216 bytes of
  shared memory but the device only provides 262144 bytes`
  （`results/fixtest_after_excerpt.log`）；sdpa 输出 shape (1,16,77,80)、
  有限、与 CPU 参照偏差 4.8e-07；无 illegal memory access、无 launch 期
  OutOfResources。
- CPU 回归 `tests/test_preflight_guard.py`：5/5 用例 PASS（超限跳过、
  未超限不跳过、无 shared 元数据不跳过、预编译失败回退、`_bench` 返回
  inf 且不进父类 benchmark），无需设备。
- PPU 回归脚本 `tests/repro_shared_memory_preflight.py`（故障形状、全新
  配置缓存）：PASSED —— 前向有限、CPU 参照偏差 4.8e-07、预检跳过告警
  8 条、launch 期 out-of-resource 0 条、无 illegal access
  （`results/preflight_repro_summary.json`）。该脚本在未 patch 的树上
  运行会因“无预检跳过”断言失败（判据有效）。
- autotune 开销：修复前后同形状同暖缓存的 autotune 均约 3–6 秒完成
  （预编译命中 Triton kernel 缓存，无额外净开销）。
- 补充：同一修复对 `mm_kernel_general`（#9402 报告的 mm 场景）同样生效：
  metaclip-huge GEMM 形状的 mm autotune 中 4 个 294912 字节（>262144）配
  置在 launch 前被预检跳过（`results/mm_smoke_excerpt.log`）。
- 回归（未受影响路径）：
  - metaclip-huge 形状冷启动 GEMM autotune（addmm 257×1280×3840、
    mm 257×1280×3840、addmm 2464×1280×1280、257×1280×5120、257×5120×1280，
    fp32，全冷 `FLAGGEMS_CACHE_DIR`/`TRITON_CACHE_DIR`）：全部通过。
  - 完整 MetaClip2Model（ViT-H/14 vision+text、随机权重、全冷缓存、
    `CUDA_LAUNCH_BLOCKING=1`）：fp32/B=32 与 bf16/B=32 各 2 轮前向通过、
    `logits_per_image` 有限。
  - attention 分步变体（连续/非连续 view × causal/bool mask/-inf mask ×
    fp32/bf16，B=32）：与 CPU 参照最大偏差 fp32 6e-07、bf16 9.5e-03、
    mask 4.8e-07，全部有限。

## 3. 边界与限制

- 修复只改变 autotune 基准阶段对“编译期即可判定超限”的配置的处理：
  从“launch 后由驱动拒绝（行为随驱动变化）”改为“launch 前跳过（确定
  性）”。配置缓存命中路径与非 autotune 单配置路径不变。
- 未验证项：故障容器的旧驱动组合（HGGC illegal memory access 的直接
  前后对比）无法在本机重建；#9402 的 mm 冷启动间歇崩溃为间歇性，未在
  本机复现。因此 hardware_status=unverified、deployable=false。
- 预编译复用 Triton kernel 缓存，正式 benchmark 命中缓存；实测修复后
  autotune 总时长与修复前同量级（compile 占主导）。

## 4. 审阅修订（PR#23 评论）后补充验证

修订 1 —— 所有候选都超限时不再 launch：

- 新增 `_assert_config_launchable`：在 best-config 缓存写入前与最终
  launch 前各断言一次选中配置（判定经 `_preflight_verdicts` 缓存，无重复
  预编译；判定键语义见下方修订 3）。
- 全超限（benchmark 选择、持久配置缓存恢复、单配置三条路径）现在抛出明
  确 `RuntimeError`：不写入 best-config 缓存、不发起 launch。
- run 级回归（真实 `LibTuner.run` + 桩判定/桩 kernel，CPU 可跑）：
  - 两个全超限候选 → RuntimeError、`fn.run` 调用 0 次、best-config 不写
    入；
  - 一个合法候选 → 仅该候选被 benchmark（1 次 bench launch），最终
    launch 使用且只使用它（BLOCK=64），并写入 best-config 缓存。
- CPU 回归 `tests/test_preflight_guard.py` 更新后 8/8 PASS（exit 0）。

修订 2 —— SKIP 退出码：

- `tests/test_preflight_guard.py` 与 `tests/repro_shared_memory_preflight.py`
  缺 triton/flag_gems/设备时退出码由 0 改为 2（与失败 1、通过 0 可区
  分），`verify` 不再把 SKIP 误判为通过。
- PPU 重跑（patched，`PYTHONPATH=/opt/FlagGems/src`，GPU7）：
  `PREFLIGHT REPRO PASSED`（exit 0），前向有限、CPU 参照偏差 4.8e-07、
  无 illegal access；完整日志存 `results/preflight_repro_run.log`。
- 带 gate 回归冒烟：attention S=77/D=80 fp32 autotune 后正确输出；
  mm 冒烟 `SMOKE OK`（mm diff 2.6e-04，4 个 294912 字节 mm 配置预检跳
  过，无 illegal access）。

修订 3 —— 判定缓存键改为编译产物同一性（后被修订 4 取代）：

- 初版判定键是 (config, 参数 dtype/shape) 签名。复审指出：同一 config
  下 call 时传入的 constexpr（如 seq len）会改变编译特化与共享内存需
  求，旧键会把"可运行"结论错误复用到超限特化上。
- 当时改为按 warmup 编译返回的 `CompiledKernel` 对象
  （`(id(kernel), device)`）缓存判定。该方案正确处理了特化切换，但引
  入了对象地址复用漏洞，最终方案见修订 4（只缓存设备上限、判定现场
  重算）；修订 3 要求的"合法→超限 / 超限→合法"特化切换回归保留至今。
- run 级回归（真实 `LibTuner.run` + 真实 `_exceeds_device_shared_memory` +
  桩驱动 + 模拟 triton kernel_cache 的"每特化一个稳定产物"）：同一
  tuner、同一 config、仅 call 时 constexpr（TILE）变化：
  - legal(TILE=1) → over-limit(TILE=2)：第二次调用被拦截，抛明确
    RuntimeError，零 launch；
  - over-limit(TILE=2) → legal(TILE=1)（新 tuner）：第二次调用正常
    launch。

修订 4 —— 判定不再按对象身份缓存（地址复用防护）：

- 复审反例：按 `(id(kernel), device)` 缓存判定时，产物被释放后新编译
  的超限产物可能复用同一对象地址，旧"放行"判定被错误套用，预检与
  launch 前的门都被绕过。
- 现在只缓存**每设备的共享内存上限**（稳定硬件属性，
  `_device_shared_limits[device]`），每次预检都 warmup 编译并现场读取
  当前产物的 `metadata.shared` 与上限比较 —— 判定永远反映即将运行的
  二进制本身，任何特化变化或地址复用都不可能携带陈旧结论。无法识别
  产物时整个检查重跑（保守但正确）。跳过告警按 `(shared, device)` 去重
  （判定是这两个数的纯函数，去重不引入陈旧判定）。
- 新增回归：
  - 单元级：同一对象地址（模拟"释放后重分配"）的产物 shared 从
    131072（放行）变为 524288 后必须被重新拦截；设备上限每设备只查询
    一次（缓存），判定随 live metadata 重算。
  - run 级（真实 `LibTuner.run`）：首个合法产物正常 launch 后，清理编
    译缓存、产物释放、同址新产物超限 —— 第二次调用被拦（明确
    RuntimeError），最终 launch 次数不再增加（零次）。
  - 既有"合法→超限 / 超限→合法"（不同 constexpr 特化）、全超限拒绝
    launch、单合法候选三条 run 级回归原样保留。
- CPU 回归更新后 12/12 PASS（exit 0）。

证据口径（按审阅要求区分）：

- 已验证（本机 driver 1.5.1）："超限配置永不发起 launch"的保护本身，包
  括 before/after 对照日志、全超限与部分超限的 run 级行为、mm 与
  attention 的端到端 autotune。
- 未验证：原始旧驱动（故障容器）上 HGGC illegal memory access 的复现与
  修复前后对比 —— 该环境无法在本机逐位重建，维持
  hardware_status=unverified、deployable=false。

## 5. 复审结论（2026-12-05，PR#23 评论 7431442767）与收敛项

复审结论：stale `id(kernel)` 预检缓存问题已正确修复，代码与定向验证
达到"代码完成、可按草稿合入"的程度。PPU 重跑 forward 有限、CPU 对照
最大偏差 4.8e-07、无 illegal access，verify 与 CI 通过。

按复审建议补齐的场景覆盖（`tests/test_preflight_guard.py`，14/14
PASS，`results/guard_regression_rev5.log`）：

- legal → over-limit、over-limit → legal（constexpr 特化切换，run 级）；
- 同地址释放后重用（单元级 + run 级，同址新超限产物被拦、launch 为
  零）；
- 不同设备上限差异（同一产物在 256KiB 设备被拦、1MiB 设备放行，判定
  跟随当前设备，按设备缓存上限互不串扰）；
- 多 artifact 混合（run 级：3 个候选 3 个不同产物，仅合法候选被
  benchmark 并用于最终 launch）；
- 全超限拒绝 launch、单合法候选最终 launch（既有）。

命令固化在 `fix.yaml` validation.commands：guard 回归（无设备可跑）+
PPU 复现脚本。本轮仅补测试与文档，修复代码未改动，PPU 复现结论
（`PREFLIGHT REPRO PASSED`，告警去重后每不同 shared 值一条）不变。

遗留收敛项（复审确认，不阻塞草稿合入）：

1. 原始故障容器/旧驱动可用时，复现同址重编译与元数据变化场景，保存
   修复前后 preflight/launch/错误日志形成 before/after 对照；
2. 平台部署验收。
3. 边界保持：能力值缓存、判定实时计算；超限时 launch 前返回清晰错
   误；软件防护结果不表述为旧驱动硬件故障已复现。

## 6. 当前驱动 before/after 基线对照（复审完成目标 1-3）

按复审完成目标，将当前 driver 1.5.1 的未修复行为固化为可复现的正式
软件基线，与修复版在同一 shape、同一候选配置集、同一设备上限下对照
（`tests/before_after_baseline.py`，结构化摘要与原始日志见
`results/before_after_baseline.{md,json}`、`results/baseline_*_run.log`）：

- **attention**（1,16,77,80 fp32 causal，故障形状）：before 中 4 个
  超限 `_attn_fwd` 配置（BLOCK_M=128/BLOCK_N=128, stages 3/4,
  PRE_LOAD_V 两变体）被 launch、由驱动在 launch 期拒绝（4 次
  `OutOfResources: Required 524288/393216`）；after 中同样 4 个配置在
  launch 前被预检跳过（0 次 launch），进入 benchmark 的候选配置数
  33→29。最佳配置（BLOCK_M:64, BLOCK_N:32, stages:3）与前向结果
  （偏差 4.768e-07）两者完全一致。
- **mm**（257×1280×3840 fp32，#9402 场景）：before 中 4 个超限
  `mm_kernel_general` 配置 launch 后被拒（4 次 `Required 294912`，
  **均为 num_stages=4**：BLOCK_M/N/K = 64/128/128、32/64/256、
  128/256/64、256/128/64，逐项见
  `results/before_after_baseline.md`）；after 中 launch 前跳过，进入
  benchmark 的候选配置数 22→18。最佳配置与前向结果（偏差 2.670e-04）
  完全一致。
- **缓存命中路径**：after 用同一 `FLAGGEMS_CACHE_DIR` 复跑 —— 两个目
  标算子（`_attn_fwd`、`mm_kernel_general`）0 次 autotune benchmark，
  best config 从持久配置缓存恢复后直接 launch（同次运行中非目标算子
  `mul_scalar_kernel` 仍有 1 次调优，与本防护无关），前向有限，无
  OutOfResources/illegal access（恢复配置同样受 launch 前的门保护，
  见 guard 回归 run 级用例）。
- 汇总：launch 期 OutOfResources 8→0；illegal access 三次运行均为 0。

**复审修订（2026-12-06，PR#23 评论 7450455857）**：

- `tests/before_after_baseline.py` 升级为模式感知判定工具
  （`--expect before|after|cachehit`）：按日志证据判定 —— before 两
  目标算子各 ≥1 次 launch 期 OutOfResources 且 0 预检跳过；after 0 次
  OutOfResources 且两目标算子各 ≥1 次预检跳过；cachehit 两目标算子 0
  次重 benchmark；前向误差超容差（attn 1e-5 / mm 1e-3）判失败。防护
  失效不再可能返回 0。判据在 CPU 上用归档日志验证
  （`tests/test_baseline_judge.py` 5/5：before 日志 = after 判据负
  例，after 日志 = cachehit 判据负例，正向例全部通过）。
- 摘要数字从原始日志重新核对（JSON 计数与日志交叉校验通过）：候选数
  标注为"进入 benchmark 的候选配置数"；mm 4 个超限配置逐项列出（均
  stages=4，修正此前 stages=3 的错误归纳）；缓存命中"0 次 autotune"
  明确限定 `_attn_fwd` + `mm_kernel_general`（mul_scalar_kernel 同次
  运行调优 1 次）。

- 复审第二轮（评论 7454203320）：共用判定函数收紧 —— attention/mm
  误差先做 `math.isfinite` 检查再比容差（nan/inf 明确 FAIL）；patched
  状态进入判定（after/cachehit 须显式 True、before 须显式 False、缺
  失 FAIL），离线 `--judge-from-log` 复核与实时运行同结论。新增篡改
  日志反例 4 项（nan 误差、cachehit 声称 patched=False、删除 patched
  标记、before 声称 patched=True），全部退出 1；既有正/负例保持通过。
  `test_baseline_judge.py` 9/9 PASS。

**口径**：before 的"launch 后 OutOfResources"是当前驱动的干净失败，
作为正式软件基线记录；它不是旧驱动 HGGC illegal memory access 的复
现。修复语义 = 把"是否安全取决于驱动版本"的超限 launch 变为与驱动无
关的"launch 前确定性跳过"。

**完成目标对照（复审 2026-12-05 目标清单）**：

1. 当前驱动未修复基线已记录（同 shape/候选/上限/日志）—— 本节与
   `results/before_after_baseline.json`；
2. 修复版超限候选全部 launch 前跳过、合法候选正常 benchmark 与最终
   launch —— attention/mm/缓存命中见本节；全超限、部分合法、同址复
   用、不同设备上限见 guard 回归 14 用例（`results/guard_regression_rev5.log`）；
3. before/after 已统一写入 `results/before_after_baseline.md`、本报告
   与 `fix.yaml` evidence，并明确基线属当前驱动行为；
4. 旧驱动 HGGC illegal-memory 复现为遗留跨驱动验证项，未将新驱动的干
   净 OutOfResources 表述为旧驱动故障复现；
5. 平台部署验收完成前维持 `draft`、`deployable=false`、
   `hardware_status=unverified`。

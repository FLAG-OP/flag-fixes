# 验证记录

## 环境

- 设备：910C 整机 8× Ascend910（64GB HBM），验证使用单卡（device 0）
- 软件：driver 26.1.1 / CANN 9.0.0（V100R001C10SPC001B250）/ torch 2.10.0+cpu / torch_npu 2.10.0 / triton 3.5.1（flagtree ascend spec）
- 目标树：`/root/FlagGems-candidate` @ `c107b318c80a1b3d667795c92370b0f4ca334ec1`（`v5.3.5-3-gc107b31`），目标文件 before sha256 `6d919451…`（pristine，与 problem30 实测基线同字节）
- 候选树工作树另有 problem29 系列未提交修复（gelu/geglu/lift_fresh/one_hot/pointwise_dynamic/argmin），与本 fix 目标文件无交集；**实际加载文件哈希与本地变更清单见 results/provenance-loaded-files.log**（pow.py 两态、pointwise_dynamic.py = HEAD + 本地 pointwise-5739 应用态 `11d18254…`，验证期间两树共用、无 pow 路径相关差异）。验证期间 pow.py 在 pristine 与 patched 两态间切换，结束后恢复原 arith-5732 工作树状态（`da6262d5…`）
- 本仓库分支已与 main 同步（merge origin/main `ed284c4`，保留 current-status.md 中 problem29 全部进展行）

## 复现（issue 条件 1）

| 树 | pow.py sha256（前 16） | FlagGems pow 2 mismatch | max ULP | 探针元素 | 路由（exp=2） | verdict |
| --- | --- | --- | ---: | --- | --- | --- |
| before（pristine） | `6d919451a2abef5e` | 231700/262144（88.4%） | 22 | `0x3360fff2` | `pow_func_tensor_scalar_kernel_rank_1` | FAIL（复现成立） |
| after（patched） | `488c26eec6bef729` | 0 | 0 | `0x33610000` | `pow2_square_func_tensor_scalar_kernel_rank_1` | PASS |

- mul / torch.square / native pow(2) / native pow(2.0) 两树均 max_ulp=0 逐位精确（repro 退出码含此 sanity 门）。
- repro 退出码覆盖：FlagGems pow **2 与 2.0 两侧**逐位一致 + 原生参照 sanity + 路由判定（exp=2 必须命中平方 kernel、exp=3 必须保持通用 kernel）。
- 原始输出 `results/repro-before.log`、`results/repro-after.log`。

## 回归矩阵（issue 条件 2）

`tests/test_pow_square_regression.py`，68 用例，两阶段子进程隔离（native 阶段不 import flag_gems）。include 用实现名 `pow_tensor_scalar` + `pow_tensor_scalar_`（首轮混用 op 名 `pow_.Scalar` 导致原地从未注册的假对照已修正）。

| | before | after |
| --- | --- | --- |
| strict（FP32 exp=2/2.0 场景）失败 | 12 | **0**（严格集 24/24 通过） |
| PASS | 32 | 44 |
| informational DIVERGES | 24 | 24 |
| 错误 | 0 | 0 |

- **布局覆盖口径（评审第 2 轮更正，如实限定）**：strict 集的布局覆盖为**连续布局**（主用例、特殊值、原地）+ 矩阵中的 `noncontig=slice/flip` 用例——但经设备端 stride 记录核实（`results/transpose-stride-analysis.json` 的 layouts 记录）：**slice 视图经 `.to("npu")` 搬运后被连续化**（stride (262144,2048,1) → (131072,1024,1)）、**flip 本身物化为连续副本**（flip 返回新张量），两者在设备端均为连续张量，其 strict PASS 属**连续对照**，不构成非连续视图覆盖。**设备端真正非连续的输入只有 transpose（及专项脚本的 device-side slice，见下节）**。
- before strict 失败 12：fp32 exp=2/2.0（2）、in-place fp32 exp=2/2.0（2，pow_tensor_scalar_ 注册后真实命中）、special=inf/probe exp=2/2.0（4）、noncontig=slice/flip exp=2/2.0（4，实际为连续对照）→ after 全部 PASS。
- 24 informational：9 个非目标指数（fp32 exp=3/-2/-1/0.5/-0.5、fp16 exp=-2/0.5/-0.5、bf16 exp=3）、int-big=4097 exp=2/2.0/3（评审反例：4097²=16785409>2²⁴ 在 fp32 舍入，通用幂路径同样如此）、in-place fp32 exp=3 控制、in-place bf16 exp=2（超出 FP32 范围）、fp16/bf16/int64/int32 exp=2/2.0（非 FP32 底数保留原路径）、noncontig=transpose exp=2/2.0（预存缺陷，issue #29）。
- **"输出未变"与"零新增错值"分开陈述（评审第 2 轮更正）**：24 个 informational 用例中 **22 个**（9 非目标指数、int-big ×3、in-place fp32 exp=3、in-place bf16 exp=2、fp16/bf16/int exp=2）的 FlagGems 输出 sha256 修复前后**逐字节相同**；**2 个 transpose 用例输出哈希发生变化**（修复改变了部分输出位型）——但按元素对照**零新增错值**（见下节转置专项）。两项断言不可混用：哈希相同仅证明输出未变；转置的正确性边界由元素级分析回答。全表哈希相同的可比用例为 54/68（变化 14 项 = 12 个 strict 修复项 + 2 个 transpose）；native 输出 sha256 68/68 相同。
- 路由证据与原地语义**纳入退出码**（评审第 3 轮第 3 项）：routing_verdict 对 pow/pow_ × exp=2/2.0/3 六条逐条断言（exp=2/2.0 必须命中 `pow2_square_func_tensor_scalar_kernel_rank_1` 且不得命中通用 kernel、exp=3 相反；缺项/空列表/走错内核均 FAIL 并指明入口与指数）——after 树六条全部正确、`routing_failures=[]`；inplace_verdict 要求 pow_ 在 native/gems 两侧 `returns_input=True` 且写入 JSON（regression-results-after.json 含 native_returns_input/gems_returns_input 字段；**逐例字段于 12-16 自同轮临时输出 `/tmp/pow-square-gvyb19mm/regression-results.json` 找回并入档**——核对 68 用例与 summary 与归档一致，仅补缺失字段，非手填；`inplace_semantics_failures=[]`、`routing_failures=[]`）。注入反例（路由缺失/返回新对象/控制指数走错内核）由离线负例覆盖并确认被拒。注：`in-place bf16 exp=2 (out of scope)` 为历史命名的 out-of-place dtype 控制用例（非原地），returns_input 不适用。
- 原始输出：`results/regression-before.log`、`results/regression-after.log`、对应 `regression-results-*.json`。

## 转置/布局专项核查（issue 停止条件 4 + 评审第 2 轮）

`tests/transpose_stride_analysis.py`（评审第 2 轮升级：**布局在设备端从连续 base 构造**（issue #29 协议），逐布局**断言并记录**设备端 shape/stride/storage_offset；transpose 与 device-side slice 断言为非连续，flip 记录为连续副本）。同逻辑值四布局 × native/pristine-gems/patched-gems：

| 布局 | 设备端布局 | before 命中 native | after 命中 native | **after 仍错** | 新增错值 | 由错转对 | 输出哈希前后 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| contiguous | 连续 | 30444 | 262144（全对） | **0** | **0** | 231700 | 变化（修复生效） |
| transpose | **非连续** (262144,1,1024) | 56 | 468 | **261676/262144** | **0** | 412 | 变化 |
| slice | **非连续** (262144,2048,1) | 15297 | 131072（全对） | **0** | **0** | 115775 | 变化（修复生效） |
| flip | 连续副本（flip 物化） | 30444 | 262144（全对） | **0** | **0** | 231700 | 变化（修复生效） |

结论分两条独立陈述：

1. **#26 回归边界（本 PR 验收）**：所有布局（含真非连续的 transpose/slice）**新增错值均为 0**——修复前与 native 一致的元素修复后全部保持一致。转置布局修复改变部分输出位型（412 元素由错转对 + 预存错值类的底数位型变化），**"零新增错值"不等于"输出未变"**，两项已分开报告。
2. **#29 预存缺陷边界（独立跟踪）**：修复后转置布局仍有 **261676/262144** 元素与 native 不一致（仅 468 对齐）；**device-side slice 布局修复后完全正确**（131072/131072）——缺陷为**转置特定**（非泛非连续问题），与 issue #29 的"输出按物理顺序写回"假设一致。**verify 通过与本 PR 回归 strict 集不含 transpose，不能推断转置已修复**；转置修复由 [issue #29](https://github.com/FLAG-OP/flag-fixes/issues/29) 独立推进（含严格测试与实际路径验证要求），不阻塞本 PR。

证据 `results/transpose-stride-analysis.json`（含逐布局 device_layout 记录与断言）、`transpose-{native,gems-before,gems-after}.log`、`transpose-stride-analysis.log`。

## 调用方 RMSNorm（issue 条件 3）

`tests/test_pow_square_rmsnorm.py`，只注册 `pow_tensor_scalar`，native/FlagGems 双进程同输入，逐阶段位级对比；输入 = issue 固定反例 + seed 1/2/3（[1,256,1024]，连续布局）。**默认严格判定对完整预期矩阵**（评审第 3 轮第 1 项）：预期输入 `issue-fixed/seed1/seed2/seed3` × 阶段 `square/mean/rsqrt/final` = 16 项由共享判定函数 `rmsnorm_verdict` 独立定义并逐项核对——**两侧键、形状、dtype、位级**；缺整组、缺任一阶段、两侧为空或数据不匹配都返回非零，失败串指明 side:input:stage:reason（判定循环不再只遍历实际返回的键，双方同时缺组/空字典不可能静默通过）；修复后 16/16 项逐位一致（expected_items=16、evaluated_items=16）。修复前采集用显式 `--record`（exit 0，仅记录）。

| 阶段 | before（--record 采集） | after（严格判定） |
| --- | --- | --- |
| square（FP32） | 231700 元素偏差，max 22 ULP | **逐位一致** |
| mean（FP32） | 80/256 元素 ±2 ULP | **逐位一致** |
| rsqrt（FP32） | 34/256 元素，max_abs 7.63e-06 | **逐位一致** |
| final（BF16） | 4 组输入碰巧逐位一致（方差差被 BF16 舍入吸收；不能据此断言全模型无影响） | **逐位一致** |

原始输出 `results/rmsnorm-before.log`（RECORD-MODE 标记）、`results/rmsnorm-after.log`、对应 JSON。

## 验收反误报自检（评审第 1 项 + 第 3 轮加固）

判定逻辑提取为共享模块 `tests/harness_verdict.py`（repro_verdict / rmsnorm_verdict / routing_verdict / inplace_verdict 纯函数，CPU 可回归），设备 harness 与离线负例共用，防止漂移。

**离线 CPU 负例** `tests/test_harness_verdict_offline.py`（无需 NPU，21 场景全过，原样导出见 `results/harness-offline-2026-12-16.log`，来源 = `results/verify-2026-12-16-clean.json` 的 `pow-square-harness-offline` stdout）：RMSNorm 8 场景（健康 16 项、双侧缺 seed3 整组、双侧空字典、双侧缺 final、单侧缺阶段、形状不匹配、dtype 不匹配、位级差异——每个负例断言失败串精确命名 side:input:stage:reason）；repro 4 场景（健康、仅坏 2.0 时原因**仅**指向 2.0、仅坏整数 2 时原因仅指向整数 2、路由为空）；routing 6 场景（健康六条、空字典、缺条目、空列表=native 回退、控制指数走错平方内核、平方内核缺失）；in-place 3 场景（健康、返回新对象、缺字段）。

**设备编排** `tests/test_pow_square_negative.py`（观察层注入，不改 flag_gems；注入经环境变量转发至 gems 子进程，8 场景全过，`results/negative-after.log`）：

| 场景 | 期望 | 实测 |
| --- | --- | --- |
| baseline repro / rmsnorm-strict（健康树） | exit 0 | exit 0 ✓ |
| --inject 2.0-only（只坏浮点 2.0，注入按 `type(exponent) is float` 限定） | exit 1 + int 2 mismatch=0/max_ulp=0 + float 2.0 恰 mismatch=1/max_ulp=1 + 失败原因仅指向 2.0 | 全部满足 ✓ |
| --inject routing-missing（目标 kernel 未命中） | exit 1 + 原因仅指向路由缺失 + 数值保持逐位精确（0,0） | 全部满足 ✓ |
| --inject stage=mean / stage=final | exit 1 | exit 1 ✓ |
| --inject stage=mean --record（记录模式显式 opt-in） | exit 0 | exit 0 ✓ |
| 离线判定回归（21 场景） | exit 0 | exit 0 ✓ |

首轮负例曾暴露注入未转发到子进程的 harness 缺陷；第 3 轮负例进一步暴露注入对两个指数都生效（2.0-only 名不副实）与判定循环只遍历返回键的漏测——均已在最终脚本修正并重跑（负例本身证明了加固的必要性）。

## 编译产物核对（issue 条件 1"避免平方分支仍计算通用 pow"）

- `results/ttir-pow2-square-after.ttir`：仅 `arith.mulf`，无 `__hmf_powf`；`results/ttiradapter-pow2-square-after.ttadapter` 函数符号 `pow2_square_func_tensor_scalar_kernel_rank_1` 亦无 `__hmf_powf`。
- `results/ttir-pow3-generic-after.ttir`：仍含 `__hmf_powf`（其他指数行为保留）。

## 性能（issue 条件 3，非硬门槛；两轮各自 native 单列）

稳态 p50（200 次同步 wall + NPU event 双口径，30 次预热，`tests/bench_pow_square.py` 双进程）：

| 项 | before 轮 native (wall/dev) | before 轮 gems | after 轮 native (wall/dev) | after 轮 gems |
| --- | ---: | ---: | ---: | ---: |
| pow(x, 2.0) 单 op | 0.0436 / 0.0324 | 0.1764 / 0.1977 | 0.0439 / 0.0365 | 0.1472 / 0.1767 |
| x*x（mul.Tensor 对照） | 0.0366 / 0.0271 | 0.0358 / 0.0290 | 0.0390 / 0.0339 | 0.0353 / 0.0307 |
| torch.square（unary 参照） | 0.0428 / 0.0301 | 0.1499 / 0.1602 | 0.0388 / 0.0357 | 0.1473 / 0.1635 |
| RMSNorm 块 | 0.1117 / 0.1096 | 0.2750 / 0.2670 | 0.1298 / 0.1170 | 0.2744 / 0.2629 |

- 两轮 native 波动 ~16%（RMSNorm 块 wall 0.1117 vs 0.1298），本机其他卡负载所致，跨轮对比以各自 native 为参照；gems 平方 kernel 相对同轮 native 的比值两轮一致（~3.4×/2.1×）。
- square_reference（上游 unary square op，纯乘法体）与 mul_reference 的差距（0.147 vs 0.035 ms）为标量/unary pointwise 代码生成的既有开销，已归档于 bench JSON（首轮的设备事件诊断未归档，本轮补齐）；该瓶颈与本 kernel 体无关，归 problem29 记录的平台 pointwise 慢问题。
- 加速比例不作为本精度修复验收标准（issue 原文）。

## 管理工具实测

| 命令 | 结果 | 输出 |
| --- | --- | --- |
| `validate` | exit 0，fixes=23 | `results/cli-validate.log` |
| `check … --target /root/FlagGems-candidate`（pristine 态） | exit 0（基线 hash 精确匹配、暂存预演后与 src/ 快照逐字节一致） | `results/cli-check.log` |
| `plan …` | exit 0 | `results/cli-plan.log` |
| `apply …` | exit 2 "Selected fixes are not approved for deployment"（deployable=false，预期拒绝） | `results/cli-apply.log` |
| `verify … --python …` | passed=true，6/6 命令 rc=0（repro/regression/rmsnorm-caller/negative/harness-offline/bench），干净树 source_dirty=false | `results/verify-2026-12-16-clean.json` |
| 补丁回滚 | 正向 apply → after `488c26ee…` 与 src/ 快照一致；反向 apply -R → 逐字节恢复 pristine `6d919451…` | `results/rollback-check.log` |

评审第 2 轮的材料更正仅涉及文档与专项脚本；评审第 3 轮将自动验收补严（共享判定函数 + 完整预期矩阵 + 路由/原地语义入退出码 + 注入限定浮点指数）——harness 逻辑变更，补丁树正常路径已在最终版本重跑（repro/regression/rmsnorm/negative/offline，见下），before 树原始数据不变、patch 哈希不变（算子精度/编译产物/性能/回滚记录复用）。

## 树状态

验证结束将候选树 `pow.py` 恢复为发现时的 arith-5732 应用态（`da6262d5…`，未提交改动，problem29 工作环境不受影响）；本 fix 的应用通过 `flag-fixes apply`（部署资格通过后）或 `git apply patches/pow-square-ascend.patch`（对 pristine 基线）进行。

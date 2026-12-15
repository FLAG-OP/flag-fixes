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
| strict（FP32 exp=2/2.0 全场景）失败 | 12 | **0** |
| PASS | 32 | 44 |
| informational DIVERGES | 24 | 24 |
| 错误 | 0 | 0 |

- before strict 失败 12：fp32 exp=2/2.0（2）、in-place fp32 exp=2/2.0（2，pow_tensor_scalar_ 注册后真实命中）、special=inf/probe exp=2/2.0（4）、noncontig=slice/flip exp=2/2.0（4）→ after 全部 PASS。
- 24 informational：9 个非目标指数（fp32 exp=3/-2/-1/0.5/-0.5、fp16 exp=-2/0.5/-0.5、bf16 exp=3）、int-big=4097 exp=2/2.0/3（评审反例：4097²=16785409>2²⁴ 在 fp32 舍入，通用幂路径同样如此）、in-place fp32 exp=3 控制、in-place bf16 exp=2（超出 FP32 范围）、fp16/bf16/int64/int32 exp=2/2.0（非 FP32 底数保留原路径）、noncontig=transpose exp=2/2.0（预存缺陷，issue #29）。
- **非目标行为逐字节保持**：两树 JSON 记录每用例 gems/native 输出 SHA256——24 个 informational 用例的 FlagGems 输出 sha256 修复前后**逐字节相同**（54/68 可比用例一致；差异仅出现在 12 个 strict 修复项与 2 个 transpose 用例），native 输出 sha256 68/68 相同。
- 路由证据（pow 与 pow_ × exp=2/2.0/3）：after 树 pow/pow_ 的 exp=2/2.0 全部命中 `pow2_square_func_tensor_scalar_kernel_rank_1`，exp=3 全部通用 kernel；in-place `returns_input=true` 且内容与 native 逐位一致。
- 原始输出：`results/regression-before.log`、`results/regression-after.log`、对应 `regression-results-*.json`。

## 转置专项核查（issue 停止条件 4）

`tests/transpose_stride_analysis.py`，同逻辑值三布局（contiguous/transpose/flip）× native/pristine-gems/patched-gems：

| 布局 | before 命中 native | after 命中 native | 新增错值 | 由错转对 | max \|ULP\| |
| --- | ---: | ---: | ---: | ---: | --- |
| contiguous | 30444 | 262144（全对） | **0** | 231700 | 22 → 0 |
| flip | 30444 | 262144（全对） | **0** | 231700 | 22 → 0 |
| transpose | 56 | 468 | **0** | 412 | 3.59e8 → 3.59e8（乱值级，预存缺陷） |

- 修复对转置 fp32 输入零新增错值；预存 stride 缺陷独立跟踪 [issue #29](https://github.com/FLAG-OP/flag-fixes/issues/29)。
- 证据 `results/transpose-stride-analysis.json`、`transpose-stride-analysis.log`。

## 调用方 RMSNorm（issue 条件 3）

`tests/test_pow_square_rmsnorm.py`，只注册 `pow_tensor_scalar`，native/FlagGems 双进程同输入，逐阶段位级对比；输入 = issue 固定反例 + seed 1/2/3（[1,256,1024]）。**默认严格判定**（评审第 1 项）：四组输入 × square/mean/rsqrt/final 全部逐位一致才 exit 0，缺项或任何差异 exit 1；修复前采集用显式 `--record`（exit 0，仅记录）。

| 阶段 | before（--record 采集） | after（严格判定） |
| --- | --- | --- |
| square（FP32） | 231700 元素偏差，max 22 ULP | **逐位一致** |
| mean（FP32） | 80/256 元素 ±2 ULP | **逐位一致** |
| rsqrt（FP32） | 34/256 元素，max_abs 7.63e-06 | **逐位一致** |
| final（BF16） | 4 组输入碰巧逐位一致（方差差被 BF16 舍入吸收；不能据此断言全模型无影响） | **逐位一致** |

原始输出 `results/rmsnorm-before.log`（RECORD-MODE 标记）、`results/rmsnorm-after.log`、对应 JSON。

## 验收反误报自检（评审第 1 项）

`tests/test_pow_square_negative.py`（观察层注入，不改 flag_gems；注入经环境变量转发至 gems 子进程）：

| 场景 | 期望 | 实测 |
| --- | --- | --- |
| baseline repro / rmsnorm-strict（健康树） | exit 0 | exit 0 ✓ |
| --inject 2.0-only（只坏 2.0） | exit 1 | exit 1 ✓ |
| --inject routing-missing（目标 kernel 未命中） | exit 1 | exit 1 ✓ |
| --inject stage=mean（中间阶段坏） | exit 1 | exit 1 ✓ |
| --inject stage=final（final 阶段坏） | exit 1 | exit 1 ✓ |
| --inject stage=mean --record（记录模式显式 opt-in） | exit 0 | exit 0 ✓ |

首轮负例曾暴露 RMSNorm 注入未转发到子进程的 harness 缺陷（注入无效），已在最终脚本修正并重跑。原始输出 `results/negative-after.log`。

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
| `verify … --python …` | passed=true，5/5 命令 rc=0（repro/regression/rmsnorm-caller/negative/bench），干净树 source_dirty=false | `results/verify-2026-12-15-clean.json` |
| 补丁回滚 | 正向 apply → after `488c26ee…` 与 src/ 快照一致；反向 apply -R → 逐字节恢复 pristine `6d919451…` | `results/rollback-check.log` |

## 树状态

验证结束将候选树 `pow.py` 恢复为发现时的 arith-5732 应用态（`da6262d5…`，未提交改动，problem29 工作环境不受影响）；本 fix 的应用通过 `flag-fixes apply`（部署资格通过后）或 `git apply patches/pow-square-ascend.patch`（对 pristine 基线）进行。

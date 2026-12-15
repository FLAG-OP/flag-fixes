# 验证记录

## 环境

- 设备：910C 整机 8× Ascend910（64GB HBM），验证使用单卡（device 0）
- 软件：driver 26.1.1 / CANN 9.0.0（V100R001C10SPC001B250）/ torch 2.10.0+cpu / torch_npu 2.10.0 / triton 3.5.1（flagtree ascend spec）
- 目标树：`/root/FlagGems-candidate` @ `c107b318c80a1b3d667795c92370b0f4ca334ec1`（`v5.3.5-3-gc107b31`），目标文件 before sha256 `6d919451…`（pristine，与 problem30 实测基线同字节）
- 候选树工作树另有 problem29 系列未提交修复（gelu/geglu/lift_fresh/one_hot/pointwise_dynamic/argmin），与本 fix 目标文件无交集；验证期间 pow.py 在 pristine 与 after 两态间切换，验证结束恢复原 arith-5732 应用态（见"树状态"）
- fix 来源：flag-fixes 本地 fix，验证时 HEAD `85b4c530`（提交前 dirty 运行）；提交后干净复跑见 results/verify-2026-12-15-clean.json

## 复现（issue 条件 1）

| 树 | pow.py sha256（前 16） | FlagGems pow 2 mismatch | max ULP | 探针元素 | 路由（exp=2） | verdict |
| --- | --- | --- | ---: | --- | --- | --- |
| before（pristine） | `6d919451a2abef5e` | 231700/262144（88.4%） | 22 | `0x3360fff2` | `pow_func_tensor_scalar_kernel_rank_1` | FAIL（复现成立） |
| after（patched） | `252098a0bac39d87` | 0 | 0 | `0x33610000` | `pow2_square_func_tensor_scalar_kernel_rank_1` | PASS |

mul / torch.square / native pow(2) / native pow(2.0) 两树均 max_ulp=0 逐位精确。整数 2 与浮点 2.0 修复前结果完全相同（同走通用幂）。原始输出 `results/repro-before.log`、`results/repro-after.log`。

## 回归矩阵（issue 条件 2）

`tests/test_pow_square_regression.py`，两阶段子进程隔离（native 阶段不 import flag_gems；首版单进程 harness 因 only_enable 污染全局注册产生假对照已作废，未作为证据）。

| | before | after |
| --- | --- | --- |
| strict（fp32 exp=2/2.0 全场景）失败 | 10 | **0** |
| PASS | 35 | 53 |
| informational DIVERGES | 19 | 11 |
| 错误 | 0 | 0 |

- before strict 失败 10：fp32 exp=2/2.0（主用例）、special=inf/probe exp=2/2.0（4）、noncontig=slice/flip exp=2/2.0（4）→ after 全部 PASS。
- after 剩余 11 informational：9 例非目标指数预存偏差（fp32 exp=3/-2/-1/0.5/-0.5、fp16 exp=-2/0.5/-0.5、bf16 exp=3）——diff_bytes 与 before 逐字节相同（265615/466169/227040/209587/462825/943/1/1624），行为严格未变；2 例 transpose 预存缺陷（见 diagnosis）。
- 额外对齐收益（before DIVERGES → after PASS）：fp16/bf16/int64/int32 exp=2/2.0（4801/868/28/26 diff bytes → 0）。
- 覆盖：6 dtype × exp 2/2.0、控制指数 3/2.5/-2/-1/0/1/0.5/-0.5/7（3 浮点 dtype）、±0/NaN/Inf/1e-40/1e-38/3e38/探针特殊值、slice/transpose/flip 非连续、in-place `pow_`（exp=2 与控制 exp=3）。
- 原始输出：`results/regression-before.log`、`results/regression-after.log`、对应 `regression-results-*.json`。

## 调用方 RMSNorm（issue 条件 3）

`tests/test_pow_square_rmsnorm.py`，只注册 `pow_tensor_scalar`，native/FlagGems 双进程同输入，逐阶段位级对比；输入 = issue 固定反例 + seed 1/2/3（[1,256,1024]）。

| 阶段 | before 最差 | after |
| --- | --- | --- |
| square（FP32） | 231700 元素偏差，max 22 ULP | **逐位一致** |
| mean（FP32） | 80/256 元素 ±2 ULP | **逐位一致** |
| rsqrt（FP32） | 34/256 元素，max_abs 7.63e-06 | **逐位一致** |
| final（BF16） | 4 组输入碰巧逐位一致（方差差被 BF16 舍入吸收；不能据此断言全模型无影响） | **逐位一致** |

原始输出 `results/rmsnorm-before.log`、`results/rmsnorm-after.log`、对应 JSON。

## 编译产物核对（issue 条件 1"避免平方分支仍计算通用 pow"）

- `results/ttir-pow2-square-after.ttir`：仅 `arith.mulf`，无 `__hmf_powf`。
- `results/ttir-pow3-generic-after.ttir`：仍含 `__hmf_powf`（其他指数行为保留）。

## 性能（issue 条件 3，非硬门槛）

稳态 p50（200 次，同步计时，`tests/bench_pow_square.py` 双进程）：

| 项 | native | gems before | gems after |
| --- | ---: | ---: | ---: |
| pow(x, 2.0) 单 op | 0.039 ms | 0.166 ms | 0.157 ms |
| x*x（mul.Tensor） | 0.036 ms | 0.043 ms | 0.037 ms |
| RMSNorm 块 | 0.140 ms | 0.335 ms | 0.312 ms |

- device 事件计时（诊断，未入 results）：通用 powf 0.188 ms → 平方 kernel 0.157 ms；但上游 unary `torch.square`（纯乘法体）同为 ~0.145 ms，tensor-tensor mul 0.034 ms——标量/unary pointwise 代码生成开销是剩余瓶颈，与本 kernel 体无关，归 problem29 记录的平台 pointwise 慢问题（host enqueue 114–131µs 等，docs/current-status.md 2026-12-08 行）。
- 加速比例不作为本精度修复验收标准（issue 原文）。

## 管理工具实测

| 命令 | 结果 | 输出 |
| --- | --- | --- |
| `validate` | exit 0，fixes=23 | `results/cli-validate.log` |
| `check … --target /root/FlagGems-candidate` | exit 0（基线 hash 精确匹配、暂存预演后与 src/ 快照逐字节一致） | `results/cli-check.log` |
| `plan …` | exit 0 | `results/cli-plan.log` |
| `apply …` | exit 2 "Selected fixes are not approved for deployment"（deployable=false，预期拒绝） | `results/cli-apply.log` |
| `verify … --python …` | passed=true，4/4 命令 rc=0（repro/regression/rmsnorm/bench），source_dirty=true（提交前运行） | `results/verify-2026-12-15.json` |
| `verify` 干净复跑 | 提交后补录 | `results/verify-2026-12-15-clean.json` |

## 树状态

验证结束将候选树 `pow.py` 恢复为发现时的 arith-5732 应用态（`da6262d5…`，未提交改动，problem29 工作环境不受影响）；本 fix 的应用通过 `flag-fixes apply`（部署资格通过后）或 `git apply patches/pow-square-ascend.patch`（对 pristine 基线）进行。

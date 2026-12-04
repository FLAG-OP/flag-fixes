# 验证记录

## 环境

- 设备：PPU-ZW810E ×1（CUDA_VISIBLE_DEVICES=0，vendor 解析 thead，cuda
  dispatch key）
- 栈：torch 2.11.0+v0.1.0.ppu2.1.0.oe，triton 3.5.0+gitcc5446cf，
  transformers 5.19.0
- 目标树：FlagGems 独立克隆 @ `0d95c20928ae2002d7d51f6d2df3307eb11bd8a3`
  （v5.4.0-2-g0d95c2092）。共享工作树 /opt/FlagGems 当时含并行 mul.py 修改
  （problem17 类），为避免混淆，全部证据在仅含本 patch 的独立克隆采集；
  baseline 日志用同一克隆 `git stash` 后的干净基线采集，之后 `git stash pop`
  恢复修复再采集 fixed 日志，两轮环境完全一致。

## 三件套（PYTHONPATH=<target>/src）

| 脚本 | 修复前 | 修复后 |
| --- | --- | --- |
| tests/repro_cpu_scalar.py | exit 1，3/3 FAIL，ValueError Pointer argument (at 0/1)（results/repro-baseline.log） | exit 0，3/3 PASS 与原生逐位一致（results/repro-fixed.log） |
| tests/test_expand_mask_chain.py | exit 1，3/3 seed FAIL 同错（results/expandmask-baseline.log） | exit 0，3 seed 与原生逐位一致（results/expandmask-fixed.log） |
| tests/test_pointwise_cpu_scalar.py | exit 1，15/24 FAIL（results/regression-baseline-r3.log） | exit 0，24/24 PASS（results/regression-fixed-r3.log） |

回归 24 用例覆盖：sub/div/add/mul 的 CPU 标量在左/右、out= 变体、inplace
（sub_/div_/mul_/add_）、dtype 提升（int64/float16/bool 标量 × float 设备
张量，含结果 dtype 一致）、rsub.Tensor、clamp/where/pow、CPU 0 维
requires_grad 标量、非 0 维 CPU 张量保持报错边界。div/pow 按预存 1ulp 口径
用 rtol=1e-5/atol=1e-6 比较，其余逐位（torch.equal）。minimum 设备守卫缺口
及 sub_/mul_/div_ 的 CPU 0 维 self 原地方向（预存响亮失败）以 NOTE 报告。

## FlagGems 官方回归（仅修复树运行）

- 首轮 26+18 个测试文件：**6728+1125 passed / 120+73 skipped**
  （results/flaggems-regression.log）。
- add_ 修正轮复跑 42 个 pointwise 相关测试文件（sub/rsub/div/divide/
  true_divide/add/mul/minimum/maximum/clamp*/pow/eq/eq_/ne/ne_/ge/gt/
  gt_scalar_/le/le_/lt/lt_/less/less_equal/subtract_/abs/exp/log/sqrt/
  reciprocal/sigmoid/tanh/relu/silu/gelu/where_self_out/lerp/addcdiv/
  addcmul/add_relu）：**7619 passed / 193 skipped，无失败**
  （results/flaggems-regression-r3.log）。

## patch/快照一致性

- `git apply --check`（基线）干净；`git apply --check --reverse`（修复树）干净。
- patch 应用后两个文件 sha256 与 fix.yaml targets[].after_sha256 及 `src/`
  快照一致（9528cfab…、454a7168…）。

## 审阅第二轮：add_ 原地写回修正（2026-12-04）

- 原生实测（stock torch，同一 PPU 环境）：`CPU 0 维 self + 设备 0 维 other`
  的原地 add_/sub_/mul_/div_ 全部抛 `RuntimeError: Expected all tensors to
  be on the same device, ...`，self 保持原值；支持方向（设备 self + CPU 0 维
  other）原地更新 self，out-of-place `cpu0 + dev` 在设备侧出结果。
- 修正前 flag_gems add_ 把 self 搬到设备计算（out0=搬移副本），而
  dispatcher 的 ADInplaceOrView 层对 `Tensor(a!)` 原地算子丢弃内核返回值、
  返回原 self —— 调用方 CPU 张量静默不更新（回归已复现：成功返回、
  `r is a`、值不变）。
- 修正：add_ 对该组合抛出与原生同消息的 RuntimeError，self 不动；支持方向
  与 out-of-place 不变。回归新增 `add_(cpu0, x_dev)` 严格用例（enable 前
  采集原生行为，enable 后对比异常类型/报错语义/self 值）与 `add_(x, cpu0)`
  支持方向用例；三件套 24 用例修复后全过、修复前 15 失败。
- sub_/mul_/div_ 的 CPU 0 维 self 原地方向为预存响亮失败（Triton 指针
  ValueError / NotImplementedError，self 不被改写，无静默错误），在回归
  KNOWN_GAPS 报告并登记为后续独立条目，不混入本 patch。

## 审阅修正轮（2026-12-04）

- 初次提交 31b92695 的 21 个文件因创建方式错误全部为损坏 blob（API
  `-f content=@file` 不展开 `@file`，每个文件被写成字面路径字符串），CI
  validate 失败；评审意见要求从保存原始实现的工作树重新提交。
- 重新提交 cea980eccf4e38a7e951268d35647f110acb324b：21 个 blob 全部经本地
  `git hash-object` 逐个比对后写入，并在远端用 contents API 逐文件回读
  base64 解码后 sha256 比对，21/21 与本目录文件逐字节一致（其中
  results/README.md 及 6 份 `*-r2.log` 为复审轮新增，见下）。
- 同输入复跑（同一 FlagGems 独立克隆，git stash 干净基线 / stash pop 修复态
  的固定流程）：`results/*-r2.log`，baseline 三件套 exit 1、fixed 三件套
  exit 0，与首轮一致。
- CI（干净检出 + 子模块，Python 3.10/3.12）：run 47249347738 于提交
  cea980ec 通过，`flag-fixes validate` 在 CI 中完整跑通。
- 本地 `flag-fixes verify pointwise-cpu-scalar`（目标为仅含本 patch 的
  FlagGems 0d95c2092 独立克隆）结果见 `results/verify-2026-12-04.json`。

## 审阅第二轮：add_ 原地写回修正（2026-12-04）

- 评审指出 add_ 在「A 为 CPU 0 维 self 且 B 在设备」时 `A = A.to(B.device)`
  只重绑局部变量，`out0=A` 写入搬移副本，调用方 CPU 张量不更新；实测确认
  dispatcher 的 ADInplaceOrView 层对 `Tensor(a!)` 原地算子丢弃内核返回值、
  返回原 self，调用表现为静默成功但值不变。
- 原生实测（stock torch，同一环境）：该组合的原地 add_/sub_/mul_/div_ 均
  RuntimeError（Expected all tensors to be on the same device ...），self
  保持原值；支持方向（设备 self + CPU 0 维 other）原地更新 self，
  out-of-place `cpu0 + dev` 在设备侧出结果。
- 修正：add_ 对该组合抛出与原生同消息的 RuntimeError，self 不动；支持方向
  与 out-of-place 不变。回归扩至 24 用例（新增 `add_(cpu0, x_dev)` 严格对齐
  —— enable 前采集原生行为、enable 后对比异常类型/报错语义/self 值 ——
  及 `add_(x, cpu0)` 支持方向），`results/*-r3.log` 成对记录：baseline
  exit 1（15 FAIL，add_ 为指针崩溃 ≠ 原生 RuntimeError）/ fixed exit 0
  （24 PASS）。官方回归 42 文件 7619 passed / 193 skipped
  （results/flaggems-regression-r3.log）。verify 结果
  results/verify-2026-12-04-r3.json（passed=true，三条命令 rc=0）。
- sub_/mul_/div_ 的 CPU 0 维 self 原地方向为预存响亮失败（指针
  ValueError / NotImplementedError，self 不被改写、无静默错误），回归
  KNOWN_GAPS 报告，登记为后续独立条目，不混入本 patch。

## 未完成事项（不作为通过记录）

- problem.md 容器侧 xbench 回归（rasyosef/splade-mini + run_model.py +
  独立 --result-root）：未执行。HF 当前限流，splade-mini 权重未拉取；
  test_expand_mask_chain.py 覆盖报错顶帧的真实 API 链路，但不等价于模型 e2e。
- 平台验收、多设备/多后端（非 thead/PPU）验证：未执行。
- 性能对照：错误修复，原版无法完成计算，无原版耗时可比（模板 benchmarks
  口径）；混合命中路径每次新增一次 0 维 H2D 搬移，纯设备路径仅参数枚举
  检查，未单独基准化。

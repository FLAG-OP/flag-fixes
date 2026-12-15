# 根因与修复方案

## 原始问题与预期行为

- 来源：problem30（2026-10-29《Pow-square 算子问题》封存记录）→ [FLAG-OP/flag-fixes#26](https://github.com/FLAG-OP/flag-fixes/issues/26)。
- 环境：910C，torch 2.10.0+cpu + torch_npu 2.10.0，Transformers 5.5.3；FlagGems Ascend pow.py sha256 `6d919451…`。Qwen3-Embedding-0.6B `layers.0.input_layernorm`，BF16 主体，RMSNorm 先转 FP32 再平方：`pow(x, 2) → mean(-1) → +eps → rsqrt → mul → BF16`。
- 现象：A100 原生、910C 原生、910C FlagGems 三路输入逐字节相同；两路原生输出逐字节相同且等于精确平方（BF16 有 8 位有效精度，平方 ≤16 位，FP32 24 位足够），FlagGems 输出 87.8956% 元素偏离 1–14 ULP（最大绝对差 2.79e-9，相对差 ~1e-6）。
- 预期行为：FP32 `pow(x, 2)` 在可精确表示平方的输入上应与原生乘法逐位对齐；其他指数、张量指数、dtype 提升语义不变。

## 根因与证据

`_ascend/ops/pow.py` 的标量重载 kernel `pow_func_tensor_scalar` 对一切指数（含常量 2）执行 `x.to(tl.float32)` 后调用 `tl_extra_shim.pow`，落到 CANN libdevice 通用幂 `__hmf_powf`（TTIR/ttadapter 保留该符号，problem30 编译缓存证据；本机修复前 TTIR 同样含 `__hmf_powf`）。通用幂为任意指数设计，`x*x` 只需一次乘法且对可精确表示的平方零舍入；实测 88.4% 元素偏离最大 22 ULP（本机确定性反例）。

证据链：

1. 路由（profiler）：修复前 exp=2 与 exp=3 均命中 `pow_func_tensor_scalar_kernel_rank_1`；修复后 exp=2 命中 `pow2_square_func_tensor_scalar_kernel_rank_1`（`results/repro-*.log` routing 节）。
2. 编译产物（TTIR）：修复后平方 kernel 仅 `arith.mulf`、无 `__hmf_powf`（`results/ttir-pow2-square-after.ttir`）；exp=3 kernel 仍 `__hmf_powf`。
3. 行为对照（`results/repro-before.log`）：`mul`、`torch.square`、native `pow(2)`、native `pow(2.0)` 全部 max_ulp=0；FlagGems `pow 2` 与 `pow 2.0` 结果完全相同（88.4%、max 22 ULP、探针 `0x3360fff2` = problem30 的 14 ULP 样例），证实整数 2 与浮点 2.0 同走通用幂路径。

PyTorch 官方 CUDA 实现对指数 2 显式 `base * base`（problem30 引用 PowKernel.cu#L150）；910C 原生内核输出等于精确乘积。

## 修复与影响

修改文件：仅 `src/flag_gems/runtime/backend/_ascend/ops/pow.py`（+1 kernel、+1 判定函数、两个包装层分支；+25/-0 行级别，见 patch）。

机制：`pow_tensor_scalar` / `pow_tensor_scalar_` 对 Python `int 2` / `float 2.0`（`isinstance(exponent, (int, float)) and exponent == 2`）改调新 kernel `pow2_square_func_tensor_scalar`；kernel 体 `xf = x.to(tl.float32); return xf * xf`。装饰器复用 pow 路径完全相同的 `pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "BOOL_TO_LONG")])`，输出 dtype 由同一 `type_promotion` 决定、store 处统一 cast（pointwise_dynamic.py:463），提升语义与通用路径逐位一致（含 bool→long）。

- fp32：单次乘法，可精确表示的平方零舍入 → 与原生逐位一致。
- fp16/bf16：fp32 精确平方 + 单次 store 舍入 = ATen opmath 口径 → 修复后与原生逐位一致（修复前有偏差，属额外对齐收益）。
- int64/int32：fp32 平方后回 cast → 修复后与原生逐位一致（修复前 powf 有偏差）。
- 其他指数/张量指数/标量底数：代码路径未改动；回归矩阵中非目标指数的 diff_bytes 修复前后逐字节相同。

影响范围：仅 Ascend 后端标量重载；不触碰 `pow.Tensor_Tensor`、`pow.Scalar`、其他后端、autograd（flag_gems 无 register_autograd 注册）。

### 与 arith-5732 的基线与共存

- 本 patch 基线 = pristine `pow.py`（`6d919451…`，problem30 实测文件与候选树 `c107b31` HEAD）。
- [arith-5732](../../../catalog/fixes/arith-5732.yaml)（外部 submodule arithFIX）修改同一文件三个 kernel 体（链式 or 括号化、半精度指数提升），与本 patch 改动区域重叠；v1 安装器拒绝共享目标文件组合，故 `conflicts: [arith-5732]` 互斥、不可叠加。
- 本机（CANN 9.0.0 + triton 3.5.1）pristine 文件编译运行正常，before 复现即在 pristine 上完成。arith-5732 针对 cann850/flagtree 0.6.0+ascend3.2 编译问题；本 fix 新增的平方 kernel 无 constexpr 分支，无链式 or 风险。若部署环境必须同时要 arith-5732 的另两处编译修复，需以其应用后的文件（`da6262d5…`）为基线重新适配本 patch（hash 将不同），或在上游统一重构后合入（上游 `0894dbf4` 已将指数统一提升、无 if 分支，与两种修复语义等价）。

## 预存缺陷（非本 fix 范围）

- **transpose 非连续输入上标量 pow 输出异常**：FlagGems 标量 pow 对转置输入的结果与同值连续输入不一致（before diff_bytes=956254 / after=722588，与 native 均不同）；before 通用 powf 路径同形态失败。同树 `fmod.Scalar`（同为 `is_tensor=[True, False]` 标量机制、无分支 kernel 体）与 `mul.Tensor` 在 transpose 输入上均与连续输入一致——缺陷 pow 专属，与本 fix 的指数特化无关。与 problem29 记录的 F-5（转置输入前向错乱，gelu 最小复现在案，见 docs/current-status.md 2026-12-08 行）疑为同类平台级问题。回归矩阵中标注 informational，待独立 follow-up（需对照 `pow_func` 的 constexpr 指数分支触发的 codegen 差异验证）。
- 通用幂路径在其他指数上的精度偏差（fp32 exp=3/-2/-1/0.5/-0.5 等 vs native diff_bytes 265615/466169/227040/209587/462825）为预存行为，本 fix 不改变（修复前后逐字节相同）；如需对齐可在后续 fix 逐一评估特化。

## 已知限制与上游跟踪

- 原始封存张量未复测（本机无 problem30 交接目录），按 issue 口径使用固定反例 + 确定性合成输入，已标注数据来源。
- kernel 计算固定走 fp32（与本文件既有约定一致）：int 输入超过 fp32 精确范围（|x| > 2^24 且平方超界）时与通用路径同精度类，不劣化；未测 |x| > 2^24 的非 2 次幂大整数逐位对齐。
- 上游（flagos-ai/FlagGems）未提 PR；合入需按上游当前文件（`0894dbf4` 之后已重构、无 if 分支）重新适配。WORKFLOW 第 8 步待做。

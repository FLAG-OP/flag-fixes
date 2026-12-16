# 根因与修复方案

## 原始问题与预期行为

- 来源：problem30（2026-10-29《Pow-square 算子问题》封存记录）→ [FLAG-OP/flag-fixes#26](https://github.com/FLAG-OP/flag-fixes/issues/26)。
- 环境：910C，torch 2.10.0+cpu + torch_npu 2.10.0，Transformers 5.5.3；FlagGems Ascend pow.py sha256 `6d919451…`。Qwen3-Embedding-0.6B `layers.0.input_layernorm`，BF16 主体，RMSNorm 先转 FP32 再平方：`pow(x, 2) → mean(-1) → +eps → rsqrt → mul → BF16`。
- 现象：A100 原生、910C 原生、910C FlagGems 三路输入逐字节相同；两路原生输出逐字节相同且等于精确平方（BF16 有 8 位有效精度，平方 ≤16 位，FP32 24 位足够），FlagGems 输出 87.8956% 元素偏离 1–14 ULP（原始封存样本，最大绝对差 2.79e-9，相对差 ~1e-6）；本机同尺寸确定性合成样本最大 22 ULP。两批数字分开报告。
- 预期行为：FP32 `pow(x, 2)` 在可精确表示平方的输入上应与原生乘法逐位对齐；其他底数类型、其他指数、张量指数、dtype 提升语义不变。

## 根因与证据

`_ascend/ops/pow.py` 的标量重载 kernel `pow_func_tensor_scalar` 对一切指数（含常量 2）执行 `x.to(tl.float32)` 后调用 `tl_extra_shim.pow`，落到 CANN libdevice 通用幂 `__hmf_powf`（TTIR/ttadapter 保留该符号，problem30 编译缓存证据；本机修复前 TTIR 同样含 `__hmf_powf`）。通用幂为任意指数设计，`x*x` 只需一次乘法且对可精确表示的平方零舍入；实测 88.4% 元素偏离最大 22 ULP（本机确定性反例）。

证据链：

1. 路由（profiler）：修复前 `torch.pow` 与 `torch.pow_` 的 exp=2 与 exp=3 均命中 `pow_func_tensor_scalar_kernel_rank_1`；修复后 pow 与 pow_ 的 exp=2/2.0 命中 `pow2_square_func_tensor_scalar_kernel_rank_1`、exp=3 仍通用（`results/repro-*.log`、`results/regression-after.log` routing 节）。注册映射 `__init__.py:894-896`（pow.Tensor_Scalar→pow_tensor_scalar、pow_.Scalar→pow_tensor_scalar_），only_enable fast path 按 `FULL_CONFIG_BY_FUNC` 的**函数名**匹配（op_registrar.py:67-96）——首轮 include 混用 op 名 `pow_.Scalar` 导致原地从未注册（假对照），已改用实现名并重采全部原地证据。
2. 编译产物（TTIR/ttadapter）：修复后平方 kernel 仅 `arith.mulf`、无 `__hmf_powf`（`results/ttir-pow2-square-after.ttir`、`results/ttiradapter-pow2-square-after.ttadapter`）；exp=3 kernel 仍 `__hmf_powf`。
3. 行为对照（`results/repro-before.log`）：`mul`、`torch.square`、native `pow(2)`、native `pow(2.0)` 全部 max_ulp=0；FlagGems `pow 2` 与 `pow 2.0` 结果完全相同（88.4%、max 22 ULP、探针 `0x3360fff2` = problem30 的 14 ULP 样例），证实整数 2 与浮点 2.0 同走通用幂路径。

PyTorch 官方 CUDA 实现对指数 2 显式 `base * base`（problem30 引用 PowKernel.cu#L150）；910C 原生内核输出等于精确乘积。

## 修复与影响

修改文件：仅 `src/flag_gems/runtime/backend/_ascend/ops/pow.py`（+1 kernel、+1 dtype/指数判定、两个包装层分支；见 patch）。

机制：`pow_tensor_scalar` / `pow_tensor_scalar_` 仅在**底数 dtype 为 float32** 且 Python `int 2` / `float 2.0`（`isinstance(exponent, (int, float)) and exponent == 2`）时改调新 kernel `pow2_square_func_tensor_scalar`；kernel 体 `xf = x.to(tl.float32); return xf * xf`（fp32 底数下 cast 为恒等）。装饰器复用 pow 路径完全相同的 `pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "BOOL_TO_LONG")])`，输出 dtype 由同一 `type_promotion` 决定、store 处统一 cast（pointwise_dynamic.py:463），提升语义与通用路径逐位一致（含 bool→long）。

**适用范围收窄（评审第 2 项）**：仅 float32 底数。理由：
- fp32 计算会把大整数平方舍入（评审反例：4097² = 16785409 > 2²⁴ → 16785408）；int-big=4097 用例证实通用幂路径同样如此（before/after 输出 sha256 逐字节相同——预存行为，非本 fix 引入，也未被本 fix 扩大）。
- 半精度底数（fp16/bf16）若走本 kernel 会重定义既有行为；首轮实现曾扩展到全部 dtype 并观察到 fp16/bf16/int 对齐收益，按评审"无法单独证明的部分保留原路径"收窄，非 FP32 底数的 exp=2 输出恢复与修复前逐字节一致（sha256 证据）。
- fp64/bool 等其余类型同理保留原路径。

影响范围：仅 Ascend 后端标量重载的 float32 底数；不触碰 `pow.Tensor_Tensor`、`pow.Scalar`、其他后端、autograd（flag_gems 无 register_autograd 注册）。原地 `pow_` 与非原地共享同一 kernel，路由与存储/返回语义分别取证（returns_input=true、内容与 native 逐位一致）。

### 与 arith-5732 的基线与共存

- 本 patch 基线 = pristine `pow.py`（`6d919451…`，problem30 实测文件与候选树 `c107b31` HEAD）。
- [arith-5732](../../../catalog/fixes/arith-5732.yaml)（外部 submodule arithFIX）修改同一文件三个 kernel 体（链式 or 括号化、半精度指数提升），与本 patch 改动区域重叠；v1 安装器拒绝共享目标文件组合，故 `conflicts: [arith-5732]` 互斥、不可叠加。
- 本机（CANN 9.0.0 + triton 3.5.1）pristine 文件编译运行正常，before 复现即在 pristine 上完成。arith-5732 针对 cann850/flagtree 0.6.0+ascend3.2 编译问题；本 fix 新增的平方 kernel 无 constexpr 分支，无链式 or 风险。若部署环境必须同时要 arith-5732 的另两处编译修复，需以其应用后的文件（`da6262d5…`）为基线重新适配本 patch（hash 会不同），或在上游统一重构后合入（上游 `0894dbf4` 已将指数统一提升、无 if 分支，与两种修复语义等价）。

## 预存缺陷（非本 fix 范围）

- **transpose 非连续输入上标量 pow 输出错误**：乱值级（max |ULP| ≈ 3.59e8），before 树即存在；device-side slice 布局在修复后完全正确（131072/131072）而转置仍错 261676/262144——缺陷**转置特定**（非泛非连续问题），与"输出按物理顺序写回"的假设一致（评审 #29 复算：转置输出按逻辑顺序展平后 sha256 等于原始未转置输入的输出，generic powf 与乘法特化同现，指向两条路径**共用的索引/布局恢复逻辑**）。同树 `fmod.Scalar`（同为 `is_tensor=[True, False]` 标量机制、无分支 kernel 体）与 `mul.Tensor` 在转置输入上均与连续输入一致——pow 专属。与 problem29 记录的 F-5（转置输入前向错乱，gelu 为正确值乱序）症状不同，是否同根因需独立定位。**独立跟踪：[issue #29](https://github.com/FLAG-OP/flag-fixes/issues/29)**（首个错误位置定位协议、共用逻辑排查方向、严格测试与实际路径验证要求）。
- 修复对转置布局的影响经设备端专项核查（`tests/transpose_stride_analysis.py`，布局在设备端构造、stride 断言）：**新增错值 0**（before 正确的 56 元素修复后全部保持正确），412 元素由错转对，仍错 261676/262144；输出哈希发生变化（修复生效的位型变化 + 预存错值类底数变化）——"零新增错值"与"输出未变"分开陈述。回归矩阵中 transpose 用例标注 informational，**strict 集不含 transpose，verify 通过不能推断转置已修复**。
- 回归矩阵的 `noncontig=slice/flip` 用例经设备端 stride 记录核实：slice 视图被 `.to("npu")` 连续化、flip 物化为连续副本——两者为**连续对照**（PASS 有效但不构成非连续覆盖）；真非连续的 device-side slice 在专项脚本中覆盖且修复后完全正确。
- 通用幂路径在其他指数上的精度偏差（fp32 exp=3/-2/-1/0.5/-0.5 等）与 int 大值平方舍入（4097²）均为预存行为，本 fix 不改变（输出 sha256 逐字节相同）；如需对齐可在后续 fix 逐一评估特化。

## 已知限制与上游跟踪

- 原始封存张量未复测（本机无 problem30 交接目录），按 issue 口径使用固定反例 + 确定性合成输入，已标注数据来源（`results/provenance-loaded-files.log`）。
- 特化不含 fp16/bf16/int 底数（评审收窄）；其 exp=2 保留通用路径既有偏差，属后续 fix 候选。
- 上游（flagos-ai/FlagGems）未提 PR；合入需按上游当前文件（`0894dbf4` 之后已重构、无 if 分支）重新适配。WORKFLOW 第 8 步待做。

# Ascend 910C FP32 pow.Tensor_Scalar 指数 2 特化为乘法，消除 Qwen3 RMSNorm 平方精度偏差（最高 22 ULP）

- ID：pow-square-ascend
- 状态：draft（未具备部署资格，910C 本机验证完成、平台验收未做）
- 负责人：null（待认领）
- 上游 issue/PR：[FLAG-OP/flag-fixes#26](https://github.com/FLAG-OP/flag-fixes/issues/26)（problem30）；上游 FlagGems 未提（WORKFLOW 第 8 步待做）
- 受影响算子、软件层、后端：`aten::pow.Tensor_Scalar` / `pow_.Scalar`（**底数 float32** 且指数为 2 时）→ FlagGems `runtime/backend/_ascend/ops/pow.py` → triton-ascend CANN libdevice `__hmf_powf`；仅 Ascend 后端
- 问题与修复后行为：修复前，可精确表示平方的 FP32 输入经 FlagGems 标量 pow 指数 2 走通用幂函数，与原生/乘法相比 88% 元素偏离 1–22 ULP（Qwen3 RMSNorm 的 FP32 平方差进入 mean/rsqrt）；修复后 **float32 底数**的指数 2（int `2` 与 float `2.0`）特化为单次乘法，输出与原生逐位一致，非 FP32 底数与其他指数/张量指数/提升语义不变（输出 sha256 逐字节未变）

## 当前结论与证据入口

- 复现与验收：`tests/repro_pow_square.py` 修复前 FAIL（88.4% 元素、max 22 ULP、探针 `0x3360fff2`）、修复后 PASS（mismatch=0、探针回到精确平方 `0x33610000`）；退出码覆盖 pow 2 与 2.0 两侧、原生参照 sanity 门与路由判定。原始日志 [results/repro-before.log](results/repro-before.log) / [results/repro-after.log](results/repro-after.log)。
- 路由证据：profiler 记录 `torch.pow` 与 `torch.pow_` 在 exp=2/2.0/控制 exp=3 的命中（pow 与 pow_ 的 exp=2/2.0 均命中平方 kernel、exp=3 仍通用）。
- 编译产物：平方 kernel TTIR/ttadapter 仅含 `arith.mulf`（无 `__hmf_powf`）；exp=3 kernel 仍 `__hmf_powf`。[results/ttir-pow2-square-after.ttir](results/ttir-pow2-square-after.ttir)
- 回归矩阵（68 用例，两阶段进程隔离，native 阶段不注册 FlagGems；**路由与原地语义纳入退出码**，routing_failures=[]、inplace_semantics_failures=[]）：修复前 strict 12 失败 → 修复后 0（严格集 24/24）；24 个 informational 用例中 **22 个输出 sha256 修复前后逐字节相同**、**2 个 transpose 用例哈希变化但零新增错值**（"输出未变"与"零新增错值"分开陈述）。slice/flip 用例经设备端 stride 记录核实实为连续对照（搬运连续化/物化副本），不构成非连续覆盖。[results/regression-results-after.json](results/regression-results-after.json)
- 调用方（Qwen3 RMSNorm 数据流）：默认严格判定对**完整预期矩阵**（4 输入 × 4 阶段 = 16 项，两侧存在性/形状/dtype/位级逐项核对，缺项/空侧/不匹配指明 side:input:stage），修复前用显式 `--record` 采集（square 偏差传播到 mean/rsqrt，final BF16 碰巧逐位一致）；修复后 **16/16 项逐位一致**。[results/rmsnorm-results-after.json](results/rmsnorm-results-after.json)
- 验收反误报自检：判定函数提取为共享模块（CPU 可回归）——离线负例 **21 场景**（缺整组/两侧空/缺阶段/形状/dtype/位级、仅坏 2.0 原因指向、路由缺失/泄漏/走错内核、in-place 返回新对象）+ 设备编排 **8 场景**（2.0-only 注入下 int 2 保持 mismatch=0、float 2.0 恰 mismatch=1/max_ulp=1、失败原因仅指向 2.0；routing-missing 原因仅指向路由且数值逐位精确）全部按预期。[results/negative-after.log](results/negative-after.log)
- 转置专项（设备端构造视图 + stride 断言）：**新增错值 0**（所有布局）；转置布局修复后**仍有 261676/262144 元素错误**（468 对齐、412 由错转对）；device-side slice 修复后完全正确（131072/131072）——缺陷转置特定，独立跟踪 [issue #29](https://github.com/FLAG-OP/flag-fixes/issues/29)；verify 通过与 strict 集不含 transpose，不能推断转置已修复。[results/transpose-stride-analysis.json](results/transpose-stride-analysis.json)
- 诊断与机制：[reports/diagnosis.md](reports/diagnosis.md)；验证记录：[reports/validation.md](reports/validation.md)。

## 基线与共存

- patch 基线：pristine `_ascend/ops/pow.py`（before sha256 `6d919451…`，与 problem30 实测文件、FlagGems `c107b31` 候选树 HEAD 同字节）。
- 与 [arith-5732](../../catalog/fixes/arith-5732.yaml) 修改同一文件且改动区域重叠，v1 安装器不支持共享目标文件组合，声明 `conflicts: [arith-5732]` 互斥；说明见 fix.yaml evidence 与 [diagnosis](reports/diagnosis.md#与-arith-5732-的基线与共存)。

## 限制

- 原始封存张量（problem30 交接目录）本机未附带，未复测；以 issue 固定反例（嵌入原始探针值）+ 同尺寸确定性输入推进，原始 14 ULP 与合成 22 ULP 分开报告，见 fix.yaml notes。
- 特化仅覆盖 float32 底数（评审收窄）；fp16/bf16/int 的 exp=2 保留通用路径既有行为（输出 sha256 逐字节未变）。
- 非连续视图的转置缺陷未修复（261676/262144 仍错，issue #29 独立推进）；本 fix 仅保证其上零新增错值。
- `deployable=false`：平台 x-benchmark 整模型回归与维护者审核未完成，`apply` 会拒绝。

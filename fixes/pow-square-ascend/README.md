# Ascend 910C FP32 pow.Tensor_Scalar 指数 2 特化为乘法，消除 Qwen3 RMSNorm 平方精度偏差（最高 22 ULP）

- ID：pow-square-ascend
- 状态：draft（未具备部署资格，910C 本机验证完成、平台验收未做）
- 负责人：null（待认领）
- 上游 issue/PR：[FLAG-OP/flag-fixes#26](https://github.com/FLAG-OP/flag-fixes/issues/26)（problem30）；上游 FlagGems 未提（WORKFLOW 第 8 步待做）
- 受影响算子、软件层、后端：`aten::pow.Tensor_Scalar` / `pow_.Scalar`（指数为 2 时）→ FlagGems `runtime/backend/_ascend/ops/pow.py` → triton-ascend CANN libdevice `__hmf_powf`；仅 Ascend 后端
- 问题与修复后行为：修复前，可精确表示平方的 FP32 输入经 FlagGems 标量 pow 指数 2 走通用幂函数，与原生/乘法相比 88% 元素偏离 1–22 ULP（Qwen3 RMSNorm 的 FP32 平方差进入 mean/rsqrt）；修复后指数 2（int `2` 与 float `2.0`）特化为单次乘法，输出与原生逐位一致，其余指数/张量指数/提升语义不变

## 当前结论与证据入口

- 复现与验收：`tests/repro_pow_square.py` 修复前 FAIL（88.4% 元素、max 22 ULP、探针 `0x3360fff2`）、修复后 PASS（mismatch=0、探针回到精确平方 `0x33610000`）；原始日志 [results/repro-before.log](results/repro-before.log) / [results/repro-after.log](results/repro-after.log)。
- 回归矩阵（64 用例，两阶段进程隔离，native 阶段不注册 FlagGems）：修复前 strict 10 失败 → 修复后 0；非目标指数 diff_bytes 修复前后逐字节相同（行为严格未变）。[results/regression-results-after.json](results/regression-results-after.json)
- 调用方（Qwen3 RMSNorm 数据流）：修复前平方偏差传播到 mean（80/256 元素）与 rsqrt（34/256），final BF16 碰巧逐位一致；修复后 4 组输入四阶段全部逐位一致。[results/rmsnorm-results-after.json](results/rmsnorm-results-after.json)
- 编译产物：平方 kernel TTIR 仅含 `arith.mulf`（无 `__hmf_powf`）；exp=3 kernel 仍 `__hmf_powf`。[results/ttir-pow2-square-after.ttir](results/ttir-pow2-square-after.ttir)
- 路由：profiler 显示 exp=2 → `pow2_square_func_tensor_scalar_kernel_rank_1`，exp=3 → `pow_func_tensor_scalar_kernel_rank_1`（repro log routing 节）。
- 诊断与机制：[reports/diagnosis.md](reports/diagnosis.md)；验证记录：[reports/validation.md](reports/validation.md)。

## 基线与共存

- patch 基线：pristine `_ascend/ops/pow.py`（before sha256 `6d919451…`，与 problem30 实测文件、FlagGems `c107b31` 候选树 HEAD 同字节）。
- 与 [arith-5732](../../catalog/fixes/arith-5732.yaml) 修改同一文件且改动区域重叠，v1 安装器不支持共享目标文件组合，声明 `conflicts: [arith-5732]` 互斥；说明见 fix.yaml evidence 与 [diagnosis](reports/diagnosis.md#与-arith-5732-的基线与共存)。

## 限制

- 原始封存张量（problem30 交接目录）本机未附带，未复测；以 issue 固定反例（嵌入原始探针值）+ 同尺寸确定性输入推进，见 fix.yaml notes。
- transpose 非连续输入上标量 pow 输出与同值连续输入不一致为预存缺陷（before/after 同形态），与本修复无关，见 [diagnosis 预存缺陷节](reports/diagnosis.md#预存缺陷非本-fix-范围)。
- `deployable=false`：平台 x-benchmark 整模型回归与维护者审核未完成，`apply` 会拒绝。
